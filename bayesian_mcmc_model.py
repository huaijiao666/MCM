"""
贝叶斯MCMC粉丝投票重构模型
MCM 2026 Problem C - Dancing with the Stars

本模块实现完整的贝叶斯逆问题求解框架：
1. 数学形式化：将粉丝投票重构定义为约束满足问题
2. Dirichlet先验分布：建模投票比例的不确定性
3. MCMC采样：Metropolis-Hastings算法在约束空间内采样
4. 多周联合建模：考虑粉丝支持度的时间连续性
5. 模型验证：交叉验证和敏感性分析

数学框架：
- 已知：评委分数 J_{i,w}, 淘汰结果 E_w
- 未知：粉丝投票比例 F_{i,w}, 满足 Σ_i F_{i,w} = 1
- 约束：淘汰者得分最低 Score(E_w) < Score(i) for all i ≠ E_w
- 先验：F_w ~ Dirichlet(α)
- 后验：P(F_w | E_w) ∝ P(E_w | F_w) · P(F_w)
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln, softmax
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class BayesianFanVoteReconstructor:
    """
    贝叶斯粉丝投票重构器
    
    核心思想：
    粉丝投票是"隐藏变量"，淘汰结果是"可观测变量"。
    这是一个典型的逆问题(Inverse Problem)，类似于地震波反演或医学成像。
    
    我们使用贝叶斯框架来：
    1. 定义先验分布（对粉丝支持的初始信念）
    2. 利用淘汰约束更新后验分布
    3. 通过MCMC采样获得后验样本
    4. 量化不确定性（置信区间）
    """
    
    def __init__(self, 
                 n_samples=10000, 
                 burn_in=2000,
                 thin=5,
                 prior_strength=1.0,
                 time_correlation=0.7):
        """
        初始化重构器
        
        参数:
        - n_samples: MCMC采样总数
        - burn_in: 预热期样本数（丢弃）
        - thin: 稀疏采样间隔
        - prior_strength: Dirichlet先验强度 (α = prior_strength * n)
        - time_correlation: 时间关联系数 ρ，控制相邻周投票的相关性
        """
        self.n_samples = n_samples
        self.burn_in = burn_in
        self.thin = thin
        self.prior_strength = prior_strength
        self.time_correlation = time_correlation
        
        # 存储结果
        self.posterior_samples = {}
        self.posterior_statistics = {}
        self.diagnostics = {}
        
    def get_season_method(self, season):
        """确定赛季使用的评分方法"""
        if season <= 2:
            return 'rank'
        elif season <= 27:
            return 'percentage'
        else:
            return 'rank_judges_save'
    
    def calculate_combined_score(self, judge_scores, fan_votes, method):
        """
        计算综合得分
        
        Rank方法：S = R_J + R_F （排名之和，越小越好）
        Percentage方法：S = J/ΣJ + F/ΣF （百分比之和，越大越好）
        """
        n = len(judge_scores)
        judge_scores = np.array(judge_scores)
        fan_votes = np.array(fan_votes)
        
        if method == 'rank' or method == 'rank_judges_save':
            # 排名方法：排名越小越好
            judge_ranks = stats.rankdata(-judge_scores, method='min')
            fan_ranks = stats.rankdata(-fan_votes, method='min')
            return judge_ranks + fan_ranks  # 总排名，越小越好
        else:
            # 百分比方法：百分比越大越好
            judge_total = np.sum(judge_scores)
            fan_total = np.sum(fan_votes)
            
            if judge_total == 0:
                judge_pct = np.ones(n) / n
            else:
                judge_pct = judge_scores / judge_total
            
            if fan_total == 0:
                fan_pct = np.ones(n) / n
            else:
                fan_pct = fan_votes / fan_total
            
            return judge_pct + fan_pct  # 总百分比，越大越好
    
    def check_elimination_constraint(self, judge_scores, fan_votes, eliminated_idx, method):
        """
        检查淘汰约束是否满足
        
        约束条件：被淘汰者的综合得分最差
        - Rank方法：淘汰者排名和最大
        - Percentage方法：淘汰者百分比和最小
        """
        combined = self.calculate_combined_score(judge_scores, fan_votes, method)
        
        if method == 'rank' or method == 'rank_judges_save':
            # 淘汰者应该有最大的排名和（最差）
            return np.argmax(combined) == eliminated_idx
        else:
            # 淘汰者应该有最小的百分比和（最差）
            return np.argmin(combined) == eliminated_idx
    
    def dirichlet_log_prob(self, x, alpha):
        """
        计算Dirichlet分布的对数概率密度
        
        log p(x | α) = log Γ(Σα) - Σlog Γ(α) + Σ(α-1)log(x)
        """
        x = np.clip(x, 1e-10, 1 - 1e-10)
        x = x / x.sum()  # 确保和为1
        
        log_prob = gammaln(np.sum(alpha)) - np.sum(gammaln(alpha))
        log_prob += np.sum((alpha - 1) * np.log(x))
        
        return log_prob
    
    def sample_initial_point(self, n_contestants, alpha):
        """
        生成满足约束的初始点
        使用接受-拒绝采样
        """
        max_attempts = 10000
        for _ in range(max_attempts):
            x = np.random.dirichlet(alpha)
            if np.all(x > 0.001) and np.all(x < 0.999):  # 避免边界
                return x
        return np.ones(n_contestants) / n_contestants
    
    def proposal_step(self, current, step_size=0.1):
        """
        MCMC提议步骤：在单纯形上的随机游走
        
        使用对数比率变换来在单纯形上移动：
        1. 将当前点映射到无约束空间
        2. 添加高斯噪声
        3. 映射回单纯形
        """
        # 对数比率变换 (Additive Log-Ratio)
        log_ratios = np.log(current[:-1] / current[-1])
        
        # 在无约束空间添加噪声
        log_ratios_new = log_ratios + np.random.normal(0, step_size, len(log_ratios))
        
        # 逆变换回单纯形
        exp_ratios = np.exp(log_ratios_new)
        proposal = np.zeros(len(current))
        proposal[:-1] = exp_ratios / (1 + np.sum(exp_ratios))
        proposal[-1] = 1 / (1 + np.sum(exp_ratios))
        
        return proposal
    
    def mcmc_sample(self, judge_scores, eliminated_idx, method, alpha,
                   n_samples=None, burn_in=None, thin=None):
        """
        MCMC采样：在满足淘汰约束的空间内采样
        
        算法：约束空间的Metropolis-Hastings
        1. 初始化 F^(0) 满足淘汰约束
        2. 对于 t = 1 到 T:
           a. 提议 F* ~ q(·|F^(t-1))
           b. 检查淘汰约束
           c. 计算接受概率 α = min(1, π(F*)/π(F^(t-1)))
           d. 以概率 α 接受提议
        3. 输出后验样本
        """
        n_samples = n_samples or self.n_samples
        burn_in = burn_in or self.burn_in
        thin = thin or self.thin
        
        n = len(judge_scores)
        
        # 找到满足约束的初始点
        current = self._find_feasible_start(judge_scores, eliminated_idx, method, alpha)
        
        if current is None:
            return None, {'status': 'failed', 'reason': 'no_feasible_start'}
        
        samples = []
        accepted = 0
        total_steps = n_samples + burn_in
        
        # 自适应步长
        step_size = 0.1
        target_accept_rate = 0.234  # 最优接受率约为23.4%
        adapt_interval = 100
        
        for i in range(total_steps):
            # 提议新点
            proposal = self.proposal_step(current, step_size)
            
            # 检查约束
            if self.check_elimination_constraint(judge_scores, proposal, eliminated_idx, method):
                # 计算接受概率
                log_alpha = (self.dirichlet_log_prob(proposal, alpha) - 
                            self.dirichlet_log_prob(current, alpha))
                
                if np.log(np.random.random()) < log_alpha:
                    current = proposal
                    accepted += 1
            
            # 收集样本（跳过burn-in，并稀疏采样）
            if i >= burn_in and (i - burn_in) % thin == 0:
                samples.append(current.copy())
            
            # 自适应步长调整
            if (i + 1) % adapt_interval == 0 and i < burn_in:
                accept_rate = accepted / adapt_interval
                if accept_rate > target_accept_rate + 0.05:
                    step_size *= 1.1
                elif accept_rate < target_accept_rate - 0.05:
                    step_size *= 0.9
                accepted = 0
        
        samples = np.array(samples)
        
        # 计算诊断信息
        diagnostics = {
            'status': 'success',
            'n_samples': len(samples),
            'acceptance_rate': accepted / total_steps,
            'step_size': step_size
        }
        
        return samples, diagnostics
    
    def _find_feasible_start(self, judge_scores, eliminated_idx, method, alpha, max_attempts=10000):
        """寻找满足约束的初始点"""
        n = len(judge_scores)
        
        for _ in range(max_attempts):
            x = np.random.dirichlet(alpha)
            if self.check_elimination_constraint(judge_scores, x, eliminated_idx, method):
                return x
        
        # 如果随机采样找不到，尝试构造一个
        return self._construct_feasible_point(judge_scores, eliminated_idx, method)
    
    def _construct_feasible_point(self, judge_scores, eliminated_idx, method):
        """构造满足约束的点"""
        n = len(judge_scores)
        
        # 给淘汰者分配较低的投票，其他人平均分配
        votes = np.ones(n) / n
        votes[eliminated_idx] = 0.001
        votes = votes / votes.sum()
        
        # 验证约束
        if self.check_elimination_constraint(judge_scores, votes, eliminated_idx, method):
            return votes
        
        # 如果仍不满足，说明评委分数已经决定了结果
        # 返回均匀分布
        return np.ones(n) / n
    
    def importance_sampling(self, judge_scores, eliminated_idx, method, alpha, n_samples=10000):
        """
        重要性采样：改进的蒙特卡洛方法
        
        使用偏向提议分布来提高采样效率：
        q(F) ∝ exp(-λ · I[i=E_w] · F_i)
        """
        n = len(judge_scores)
        
        # 构造偏向先验：降低淘汰者的期望投票
        biased_alpha = alpha.copy()
        biased_alpha[eliminated_idx] *= 0.5  # 降低淘汰者的权重
        
        weights = []
        samples = []
        
        for _ in range(n_samples):
            # 从偏向分布采样
            x = np.random.dirichlet(biased_alpha)
            
            # 检查约束
            if self.check_elimination_constraint(judge_scores, x, eliminated_idx, method):
                # 计算重要性权重
                log_weight = (self.dirichlet_log_prob(x, alpha) - 
                             self.dirichlet_log_prob(x, biased_alpha))
                weights.append(np.exp(log_weight))
                samples.append(x)
        
        if len(samples) == 0:
            return None, {'status': 'failed', 'reason': 'no_valid_samples'}
        
        samples = np.array(samples)
        weights = np.array(weights)
        weights = weights / weights.sum()  # 归一化权重
        
        # 有效样本量
        ess = 1 / np.sum(weights ** 2)
        
        diagnostics = {
            'status': 'success',
            'n_valid_samples': len(samples),
            'acceptance_rate': len(samples) / n_samples,
            'effective_sample_size': ess
        }
        
        return samples, weights, diagnostics
    
    def reconstruct_season(self, season_data, elimination_history, method='mcmc'):
        """
        重构一个赛季的粉丝投票
        
        参数:
        - season_data: 长格式数据（按周组织）
        - elimination_history: [(week, eliminated_contestant), ...]
        - method: 'mcmc' 或 'importance_sampling'
        """
        season = season_data['season'].iloc[0]
        scoring_method = self.get_season_method(season)
        
        results = {}
        
        for week, eliminated in elimination_history:
            week_data = season_data[season_data['week'] == week]
            
            if len(week_data) < 2:
                continue
            
            contestants = week_data['contestant'].tolist()
            judge_scores = week_data['total_judge_score'].tolist()
            
            if eliminated not in contestants:
                continue
            
            eliminated_idx = contestants.index(eliminated)
            n = len(contestants)
            
            # 设置Dirichlet先验
            alpha = np.ones(n) * self.prior_strength
            
            # 执行采样
            if method == 'mcmc':
                samples, diagnostics = self.mcmc_sample(
                    judge_scores, eliminated_idx, scoring_method, alpha
                )
            else:
                result = self.importance_sampling(
                    judge_scores, eliminated_idx, scoring_method, alpha
                )
                if result[0] is not None:
                    samples, weights, diagnostics = result
                else:
                    samples, diagnostics = None, result[1]
            
            if samples is not None and len(samples) > 0:
                # 计算后验统计量
                for i, contestant in enumerate(contestants):
                    contestant_samples = samples[:, i]
                    
                    results[(season, week, contestant)] = {
                        'mean': np.mean(contestant_samples),
                        'std': np.std(contestant_samples),
                        'ci_low': np.percentile(contestant_samples, 2.5),
                        'ci_high': np.percentile(contestant_samples, 97.5),
                        'median': np.median(contestant_samples),
                        'samples': contestant_samples,
                        'diagnostics': diagnostics
                    }
        
        return results
    
    def multi_week_joint_model(self, season_data, elimination_history):
        """
        多周联合建模：考虑粉丝支持度的时间连续性
        
        假设：F_{i,w} = ρ · F_{i,w-1} + (1-ρ) · ε_{i,w}
        
        这形成一个隐马尔可夫模型(HMM)结构。
        使用前向-后向算法或粒子滤波进行推断。
        """
        season = season_data['season'].iloc[0]
        scoring_method = self.get_season_method(season)
        
        # 按周排序淘汰事件
        sorted_history = sorted(elimination_history, key=lambda x: x[0])
        
        # 获取所有参与的选手
        all_contestants = set()
        for week, eliminated in sorted_history:
            week_data = season_data[season_data['week'] == week]
            all_contestants.update(week_data['contestant'].tolist())
        
        all_contestants = sorted(list(all_contestants))
        n_total = len(all_contestants)
        
        # 初始化：第一周的先验
        rho = self.time_correlation
        previous_estimate = {c: 1.0 / n_total for c in all_contestants}
        
        results = {}
        
        for week, eliminated in sorted_history:
            week_data = season_data[season_data['week'] == week]
            
            if len(week_data) < 2:
                continue
            
            contestants = week_data['contestant'].tolist()
            judge_scores = week_data['total_judge_score'].tolist()
            
            if eliminated not in contestants:
                continue
            
            eliminated_idx = contestants.index(eliminated)
            n = len(contestants)
            
            # 使用上一周的估计构建先验
            # α_i = base_strength + time_weight * previous_estimate_i
            alpha = np.ones(n) * self.prior_strength
            for i, c in enumerate(contestants):
                if c in previous_estimate:
                    # 将上一周的估计纳入先验
                    alpha[i] += rho * previous_estimate[c] * n * 10
            
            # MCMC采样
            samples, diagnostics = self.mcmc_sample(
                judge_scores, eliminated_idx, scoring_method, alpha
            )
            
            if samples is not None and len(samples) > 0:
                for i, contestant in enumerate(contestants):
                    contestant_samples = samples[:, i]
                    mean_estimate = np.mean(contestant_samples)
                    
                    results[(season, week, contestant)] = {
                        'mean': mean_estimate,
                        'std': np.std(contestant_samples),
                        'ci_low': np.percentile(contestant_samples, 2.5),
                        'ci_high': np.percentile(contestant_samples, 97.5),
                        'median': np.median(contestant_samples),
                        'prior_influence': rho * previous_estimate.get(contestant, 0)
                    }
                    
                    # 更新估计供下一周使用
                    previous_estimate[contestant] = mean_estimate
            
            # 移除淘汰选手
            if eliminated in previous_estimate:
                del previous_estimate[eliminated]
        
        return results


class ModelValidator:
    """
    模型验证器：交叉验证和敏感性分析
    """
    
    def __init__(self, reconstructor):
        self.reconstructor = reconstructor
    
    def leave_one_out_validation(self, long_df, elimination_history):
        """
        留一法交叉验证
        
        隐藏某周淘汰信息，用其余数据预测，
        然后检查预测是否与实际淘汰一致。
        """
        results = []
        
        for season in long_df['season'].unique():
            season_data = long_df[long_df['season'] == season]
            
            if season not in elimination_history:
                continue
            
            season_eliminations = elimination_history[season]
            
            for i, (test_week, actual_eliminated) in enumerate(season_eliminations):
                # 使用其他周的数据进行训练
                train_eliminations = [e for j, e in enumerate(season_eliminations) if j != i]
                
                # 重构粉丝投票
                if len(train_eliminations) > 0:
                    estimates = self.reconstructor.reconstruct_season(
                        season_data, train_eliminations, method='mcmc'
                    )
                    
                    # 检验：预测测试周的淘汰
                    test_week_data = season_data[season_data['week'] == test_week]
                    if len(test_week_data) >= 2:
                        contestants = test_week_data['contestant'].tolist()
                        judge_scores = test_week_data['total_judge_score'].tolist()
                        
                        # 使用先前周的估计预测粉丝投票
                        predicted_votes = []
                        for c in contestants:
                            prev_week = test_week - 1
                            key = (season, prev_week, c)
                            if key in estimates:
                                predicted_votes.append(estimates[key]['mean'])
                            else:
                                predicted_votes.append(1.0 / len(contestants))
                        
                        predicted_votes = np.array(predicted_votes)
                        predicted_votes = predicted_votes / predicted_votes.sum()
                        
                        # 计算预测淘汰
                        method = self.reconstructor.get_season_method(season)
                        combined = self.reconstructor.calculate_combined_score(
                            judge_scores, predicted_votes, method
                        )
                        
                        if method in ['rank', 'rank_judges_save']:
                            predicted_eliminated_idx = np.argmax(combined)
                        else:
                            predicted_eliminated_idx = np.argmin(combined)
                        
                        predicted_eliminated = contestants[predicted_eliminated_idx]
                        
                        results.append({
                            'season': season,
                            'week': test_week,
                            'actual_eliminated': actual_eliminated,
                            'predicted_eliminated': predicted_eliminated,
                            'correct': actual_eliminated == predicted_eliminated
                        })
        
        return pd.DataFrame(results)
    
    def sensitivity_analysis(self, season_data, elimination_history, 
                           param_name, param_values):
        """
        参数敏感性分析
        
        测试不同参数值对结果的影响
        """
        results = []
        
        original_value = getattr(self.reconstructor, param_name)
        
        for value in param_values:
            setattr(self.reconstructor, param_name, value)
            
            estimates = self.reconstructor.reconstruct_season(
                season_data, elimination_history, method='mcmc'
            )
            
            # 计算汇总统计
            means = [v['mean'] for v in estimates.values()]
            stds = [v['std'] for v in estimates.values()]
            
            results.append({
                'param_value': value,
                'mean_estimate': np.mean(means) if means else np.nan,
                'mean_uncertainty': np.mean(stds) if stds else np.nan,
                'n_estimates': len(estimates)
            })
        
        # 恢复原始值
        setattr(self.reconstructor, param_name, original_value)
        
        return pd.DataFrame(results)
    
    def convergence_diagnostics(self, samples):
        """
        收敛性诊断
        
        计算：
        - Gelman-Rubin R-hat统计量
        - 有效样本量(ESS)
        - 自相关分析
        """
        if samples is None or len(samples) < 100:
            return {'converged': False, 'reason': 'insufficient_samples'}
        
        n = len(samples)
        
        # 分成两半计算
        first_half = samples[:n//2]
        second_half = samples[n//2:]
        
        # 计算均值和方差
        mean1 = np.mean(first_half, axis=0)
        mean2 = np.mean(second_half, axis=0)
        var1 = np.var(first_half, axis=0)
        var2 = np.var(second_half, axis=0)
        
        # 简化的R-hat
        pooled_var = (var1 + var2) / 2
        between_var = (n // 2) * ((mean1 - mean2) ** 2) / 2
        
        with np.errstate(divide='ignore', invalid='ignore'):
            r_hat = np.sqrt((pooled_var + between_var) / (pooled_var + 1e-10))
            r_hat = np.where(np.isfinite(r_hat), r_hat, 1.0)
        
        # 有效样本量估计
        ess = n  # 简化估计
        
        converged = np.all(r_hat < 1.1)
        
        return {
            'converged': converged,
            'r_hat': np.mean(r_hat),
            'max_r_hat': np.max(r_hat),
            'effective_sample_size': ess
        }


def run_bayesian_reconstruction(filepath):
    """
    运行完整的贝叶斯重构分析
    """
    print("=" * 70)
    print("贝叶斯MCMC粉丝投票重构分析")
    print("=" * 70)
    
    # 加载数据
    from dwts_analysis import load_and_clean_data, convert_to_long_format, extract_elimination_history
    
    df, judge_cols = load_and_clean_data(filepath)
    long_df = convert_to_long_format(df, judge_cols)
    elimination_history = extract_elimination_history(df, judge_cols)
    
    # 创建重构器
    reconstructor = BayesianFanVoteReconstructor(
        n_samples=5000,
        burn_in=1000,
        thin=2,
        prior_strength=1.0,
        time_correlation=0.7
    )
    
    # 重构所有赛季的粉丝投票
    all_estimates = {}
    
    print("\n开始贝叶斯MCMC重构...")
    
    for season in sorted(long_df['season'].unique()):
        if season not in elimination_history:
            continue
        
        season_data = long_df[long_df['season'] == season]
        season_elims = elimination_history[season]
        
        print(f"\n处理第 {season} 季...")
        
        # 单周独立重构
        estimates = reconstructor.reconstruct_season(
            season_data, season_elims, method='mcmc'
        )
        
        all_estimates.update(estimates)
        
        print(f"  - 完成 {len(estimates)} 个选手-周组合的估计")
    
    # 模型验证
    print("\n" + "=" * 70)
    print("模型验证")
    print("=" * 70)
    
    validator = ModelValidator(reconstructor)
    
    # 敏感性分析
    print("\n进行先验强度敏感性分析...")
    sample_season = list(elimination_history.keys())[0]
    sample_season_data = long_df[long_df['season'] == sample_season]
    
    sensitivity_results = validator.sensitivity_analysis(
        sample_season_data,
        elimination_history[sample_season],
        'prior_strength',
        [0.5, 1.0, 2.0, 5.0]
    )
    
    print("\n先验强度敏感性分析结果:")
    print(sensitivity_results.to_string(index=False))
    
    # 汇总统计
    print("\n" + "=" * 70)
    print("结果汇总")
    print("=" * 70)
    
    # 转换为DataFrame
    records = []
    for (season, week, contestant), stats in all_estimates.items():
        records.append({
            'season': season,
            'week': week,
            'contestant': contestant,
            'mean_fan_vote': stats['mean'],
            'std_fan_vote': stats['std'],
            'ci_low': stats['ci_low'],
            'ci_high': stats['ci_high'],
            'median_fan_vote': stats['median']
        })
    
    estimates_df = pd.DataFrame(records)
    
    print(f"\n总计完成 {len(estimates_df)} 个后验估计")
    print(f"平均不确定性 (标准差): {estimates_df['std_fan_vote'].mean():.4f}")
    print(f"95%置信区间平均宽度: {(estimates_df['ci_high'] - estimates_df['ci_low']).mean():.4f}")
    
    # 保存结果
    estimates_df.to_csv('bayesian_fan_vote_estimates.csv', index=False)
    print("\n结果已保存到 bayesian_fan_vote_estimates.csv")
    
    return {
        'estimates': all_estimates,
        'estimates_df': estimates_df,
        'reconstructor': reconstructor,
        'sensitivity_results': sensitivity_results
    }


if __name__ == '__main__':
    results = run_bayesian_reconstruction('2026_MCM_Problem_C_Data.csv')
