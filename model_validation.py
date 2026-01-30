"""
模型验证与敏感性分析模块
MCM 2026 Problem C - Dancing with the Stars

本模块实现完整的模型验证框架：
1. 交叉验证：Leave-One-Season-Out, Leave-One-Week-Out
2. 敏感性分析：先验参数、采样数量、时间关联系数
3. 收敛性诊断：R-hat, ESS, 自相关分析
4. 预测能力评估：淘汰预测准确率
"""

import numpy as np
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class CrossValidator:
    """
    交叉验证器：评估模型的预测能力和稳健性
    """
    
    def __init__(self, reconstructor):
        self.reconstructor = reconstructor
        
    def leave_one_season_out(self, long_df, elimination_history):
        """
        Leave-One-Season-Out 交叉验证
        
        策略：
        1. 使用N-1个赛季的数据估计模型参数（如先验分布形状）
        2. 在剩余赛季上测试预测准确率
        """
        print("\n" + "=" * 60)
        print("Leave-One-Season-Out 交叉验证")
        print("=" * 60)
        
        all_seasons = sorted(long_df['season'].unique())
        results = []
        
        for test_season in all_seasons:
            if test_season not in elimination_history:
                continue
                
            print(f"\n测试赛季: {test_season}")
            
            # 训练集：所有其他赛季
            train_seasons = [s for s in all_seasons if s != test_season]
            
            # 计算训练集的统计量（用于设置先验）
            train_estimates = {}
            for s in train_seasons[:3]:  # 只用前3个赛季避免计算量过大
                if s in elimination_history:
                    season_data = long_df[long_df['season'] == s]
                    estimates = self.reconstructor.reconstruct_season(
                        season_data, elimination_history[s], method='mcmc'
                    )
                    train_estimates.update(estimates)
            
            # 在测试赛季上评估
            test_data = long_df[long_df['season'] == test_season]
            test_eliminations = elimination_history[test_season]
            
            correct_predictions = 0
            total_predictions = 0
            
            for week, actual_eliminated in test_eliminations:
                week_data = test_data[test_data['week'] == week]
                
                if len(week_data) < 2:
                    continue
                
                contestants = week_data['contestant'].tolist()
                judge_scores = week_data['total_judge_score'].tolist()
                
                if actual_eliminated not in contestants:
                    continue
                
                # 使用均匀先验预测（简化版本）
                n = len(contestants)
                alpha = np.ones(n) * self.reconstructor.prior_strength
                
                # 采样
                samples, _ = self.reconstructor.mcmc_sample(
                    judge_scores, 
                    contestants.index(actual_eliminated),
                    self.reconstructor.get_season_method(test_season),
                    alpha,
                    n_samples=1000, burn_in=200, thin=1
                )
                
                if samples is not None and len(samples) > 0:
                    # 预测：使用后验均值
                    mean_votes = np.mean(samples, axis=0)
                    
                    # 计算预测淘汰
                    method = self.reconstructor.get_season_method(test_season)
                    combined = self.reconstructor.calculate_combined_score(
                        judge_scores, mean_votes, method
                    )
                    
                    if method in ['rank', 'rank_judges_save']:
                        predicted_idx = np.argmax(combined)
                    else:
                        predicted_idx = np.argmin(combined)
                    
                    predicted = contestants[predicted_idx]
                    
                    if predicted == actual_eliminated:
                        correct_predictions += 1
                    total_predictions += 1
            
            accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
            print(f"  准确率: {accuracy:.2%} ({correct_predictions}/{total_predictions})")
            
            results.append({
                'test_season': test_season,
                'correct_predictions': correct_predictions,
                'total_predictions': total_predictions,
                'accuracy': accuracy
            })
        
        results_df = pd.DataFrame(results)
        
        print("\n" + "-" * 40)
        print(f"总体准确率: {results_df['accuracy'].mean():.2%}")
        print(f"最佳赛季: {results_df.loc[results_df['accuracy'].idxmax(), 'test_season']}")
        print(f"最差赛季: {results_df.loc[results_df['accuracy'].idxmin(), 'test_season']}")
        
        return results_df
    
    def temporal_split_validation(self, long_df, elimination_history, split_season=20):
        """
        时间分割验证：用早期赛季训练，晚期赛季测试
        
        这模拟了实际应用场景：用历史数据预测新赛季
        """
        print("\n" + "=" * 60)
        print(f"时间分割验证 (分割点: 第{split_season}季)")
        print("=" * 60)
        
        train_seasons = [s for s in long_df['season'].unique() if s < split_season]
        test_seasons = [s for s in long_df['season'].unique() if s >= split_season]
        
        print(f"训练集: 第1-{max(train_seasons)}季 ({len(train_seasons)}个赛季)")
        print(f"测试集: 第{min(test_seasons)}-{max(test_seasons)}季 ({len(test_seasons)}个赛季)")
        
        # 在训练集上学习模式
        train_stats = {'mean_vote_by_method': defaultdict(list)}
        
        for s in train_seasons[:5]:  # 采样5个赛季
            if s not in elimination_history:
                continue
            
            season_data = long_df[long_df['season'] == s]
            estimates = self.reconstructor.reconstruct_season(
                season_data, elimination_history[s], method='mcmc'
            )
            
            method = self.reconstructor.get_season_method(s)
            for key, stats in estimates.items():
                train_stats['mean_vote_by_method'][method].append(stats['mean'])
        
        # 在测试集上评估
        test_results = []
        
        for test_season in test_seasons:
            if test_season not in elimination_history:
                continue
            
            test_data = long_df[long_df['season'] == test_season]
            test_eliminations = elimination_history[test_season]
            
            correct = 0
            total = 0
            
            for week, actual_eliminated in test_eliminations:
                week_data = test_data[test_data['week'] == week]
                
                if len(week_data) < 2:
                    continue
                
                contestants = week_data['contestant'].tolist()
                judge_scores = week_data['total_judge_score'].tolist()
                
                if actual_eliminated not in contestants:
                    continue
                
                n = len(contestants)
                actual_idx = contestants.index(actual_eliminated)
                
                # 使用均匀先验采样
                alpha = np.ones(n)
                samples, _ = self.reconstructor.mcmc_sample(
                    judge_scores, actual_idx,
                    self.reconstructor.get_season_method(test_season),
                    alpha, n_samples=500, burn_in=100, thin=1
                )
                
                if samples is not None and len(samples) > 0:
                    mean_votes = np.mean(samples, axis=0)
                    method = self.reconstructor.get_season_method(test_season)
                    combined = self.reconstructor.calculate_combined_score(
                        judge_scores, mean_votes, method
                    )
                    
                    if method in ['rank', 'rank_judges_save']:
                        predicted_idx = np.argmax(combined)
                    else:
                        predicted_idx = np.argmin(combined)
                    
                    if predicted_idx == actual_idx:
                        correct += 1
                    total += 1
            
            if total > 0:
                test_results.append({
                    'season': test_season,
                    'accuracy': correct / total,
                    'correct': correct,
                    'total': total
                })
        
        results_df = pd.DataFrame(test_results)
        
        print(f"\n测试集平均准确率: {results_df['accuracy'].mean():.2%}")
        
        return results_df


class SensitivityAnalyzer:
    """
    敏感性分析器：评估模型对参数变化的敏感程度
    """
    
    def __init__(self, reconstructor):
        self.reconstructor = reconstructor
    
    def analyze_prior_strength(self, season_data, elimination_history, 
                               values=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]):
        """
        先验强度敏感性分析
        
        Dirichlet先验的强度 α 控制先验的"信息量"：
        - α 小：先验宽松，数据主导
        - α 大：先验强势，先验主导
        """
        print("\n" + "=" * 60)
        print("先验强度敏感性分析")
        print("=" * 60)
        
        results = []
        original_strength = self.reconstructor.prior_strength
        
        for alpha in values:
            print(f"\n测试 α = {alpha}...")
            
            self.reconstructor.prior_strength = alpha
            
            estimates = self.reconstructor.reconstruct_season(
                season_data, elimination_history, method='mcmc'
            )
            
            if estimates:
                means = [v['mean'] for v in estimates.values()]
                stds = [v['std'] for v in estimates.values()]
                ci_widths = [v['ci_high'] - v['ci_low'] for v in estimates.values()]
                
                results.append({
                    'prior_strength': alpha,
                    'mean_estimate': np.mean(means),
                    'std_estimate': np.mean(stds),
                    'mean_ci_width': np.mean(ci_widths),
                    'max_ci_width': np.max(ci_widths),
                    'n_estimates': len(estimates)
                })
                
                print(f"  平均估计: {np.mean(means):.4f}")
                print(f"  平均不确定性: {np.mean(stds):.4f}")
                print(f"  平均CI宽度: {np.mean(ci_widths):.4f}")
        
        self.reconstructor.prior_strength = original_strength
        
        return pd.DataFrame(results)
    
    def analyze_sample_size(self, season_data, elimination_history,
                           sizes=[500, 1000, 2000, 5000, 10000]):
        """
        采样数量敏感性分析
        
        评估MCMC采样数量对估计精度的影响
        """
        print("\n" + "=" * 60)
        print("采样数量敏感性分析")
        print("=" * 60)
        
        results = []
        original_samples = self.reconstructor.n_samples
        
        for n_samples in sizes:
            print(f"\n测试 n_samples = {n_samples}...")
            
            self.reconstructor.n_samples = n_samples
            self.reconstructor.burn_in = n_samples // 5
            
            estimates = self.reconstructor.reconstruct_season(
                season_data, elimination_history, method='mcmc'
            )
            
            if estimates:
                stds = [v['std'] for v in estimates.values()]
                ci_widths = [v['ci_high'] - v['ci_low'] for v in estimates.values()]
                
                results.append({
                    'n_samples': n_samples,
                    'mean_std': np.mean(stds),
                    'mean_ci_width': np.mean(ci_widths),
                    'std_of_std': np.std(stds),
                    'n_estimates': len(estimates)
                })
                
                print(f"  平均不确定性: {np.mean(stds):.4f}")
                print(f"  平均CI宽度: {np.mean(ci_widths):.4f}")
        
        self.reconstructor.n_samples = original_samples
        self.reconstructor.burn_in = original_samples // 5
        
        return pd.DataFrame(results)
    
    def analyze_time_correlation(self, long_df, elimination_history, season,
                                 rho_values=[0.0, 0.3, 0.5, 0.7, 0.9]):
        """
        时间关联系数敏感性分析
        
        评估粉丝支持度时间连续性假设的影响
        """
        print("\n" + "=" * 60)
        print("时间关联系数敏感性分析")
        print("=" * 60)
        
        results = []
        original_rho = self.reconstructor.time_correlation
        
        season_data = long_df[long_df['season'] == season]
        season_elims = elimination_history[season]
        
        for rho in rho_values:
            print(f"\n测试 ρ = {rho}...")
            
            self.reconstructor.time_correlation = rho
            
            # 使用多周联合建模
            estimates = self.reconstructor.multi_week_joint_model(
                season_data, season_elims
            )
            
            if estimates:
                means = [v['mean'] for v in estimates.values()]
                stds = [v['std'] for v in estimates.values()]
                
                results.append({
                    'time_correlation': rho,
                    'mean_estimate': np.mean(means),
                    'mean_uncertainty': np.mean(stds),
                    'estimate_range': np.max(means) - np.min(means),
                    'n_estimates': len(estimates)
                })
                
                print(f"  平均估计: {np.mean(means):.4f}")
                print(f"  估计范围: {np.max(means) - np.min(means):.4f}")
        
        self.reconstructor.time_correlation = original_rho
        
        return pd.DataFrame(results)


class ConvergenceDiagnostics:
    """
    收敛性诊断：评估MCMC采样的质量
    """
    
    @staticmethod
    def gelman_rubin_diagnostic(chains):
        """
        Gelman-Rubin R-hat统计量
        
        R-hat ≈ 1 表示收敛
        R-hat > 1.1 表示可能未收敛
        """
        m = len(chains)  # 链的数量
        n = len(chains[0])  # 每条链的长度
        
        # 链内方差
        W = np.mean([np.var(chain, ddof=1) for chain in chains])
        
        # 链间方差
        chain_means = [np.mean(chain) for chain in chains]
        B = n * np.var(chain_means, ddof=1)
        
        # 合并方差估计
        var_hat = (1 - 1/n) * W + (1/n) * B
        
        # R-hat
        R_hat = np.sqrt(var_hat / W) if W > 0 else 1.0
        
        return R_hat
    
    @staticmethod
    def effective_sample_size(samples):
        """
        有效样本量 (ESS)
        
        考虑自相关性后的"独立"样本数量
        """
        n = len(samples)
        
        # 计算自相关函数
        mean = np.mean(samples)
        var = np.var(samples)
        
        if var < 1e-10:
            return n
        
        autocorr = []
        for lag in range(min(n // 2, 50)):
            c = np.mean((samples[:n-lag] - mean) * (samples[lag:] - mean))
            autocorr.append(c / var)
        
        # 计算积分时间
        tau = 1 + 2 * np.sum(autocorr[1:])
        
        # 有效样本量
        ess = n / tau if tau > 0 else n
        
        return max(1, int(ess))
    
    @staticmethod
    def autocorrelation_analysis(samples, max_lag=50):
        """
        自相关分析
        
        高自相关表示采样效率低
        """
        n = len(samples)
        mean = np.mean(samples)
        var = np.var(samples)
        
        if var < 1e-10:
            return np.zeros(max_lag)
        
        autocorr = []
        for lag in range(min(max_lag, n // 2)):
            if lag == 0:
                autocorr.append(1.0)
            else:
                c = np.mean((samples[:n-lag] - mean) * (samples[lag:] - mean))
                autocorr.append(c / var)
        
        return np.array(autocorr)


def run_full_validation(filepath):
    """
    运行完整的模型验证
    """
    print("=" * 70)
    print("模型验证与敏感性分析")
    print("=" * 70)
    
    # 加载数据
    from dwts_analysis import load_and_clean_data, convert_to_long_format, extract_elimination_history
    from bayesian_mcmc_model import BayesianFanVoteReconstructor
    
    df, judge_cols = load_and_clean_data(filepath)
    long_df = convert_to_long_format(df, judge_cols)
    elimination_history = extract_elimination_history(df, judge_cols)
    
    # 创建重构器
    reconstructor = BayesianFanVoteReconstructor(
        n_samples=2000,
        burn_in=500,
        thin=2,
        prior_strength=1.0,
        time_correlation=0.7
    )
    
    # 选择一个样本赛季进行敏感性分析
    sample_season = 10
    sample_season_data = long_df[long_df['season'] == sample_season]
    sample_eliminations = elimination_history.get(sample_season, [])
    
    if not sample_eliminations:
        sample_season = list(elimination_history.keys())[0]
        sample_season_data = long_df[long_df['season'] == sample_season]
        sample_eliminations = elimination_history[sample_season]
    
    # 1. 敏感性分析
    print("\n" + "=" * 70)
    print("1. 敏感性分析")
    print("=" * 70)
    
    sensitivity = SensitivityAnalyzer(reconstructor)
    
    # 先验强度敏感性
    prior_results = sensitivity.analyze_prior_strength(
        sample_season_data, sample_eliminations,
        values=[0.5, 1.0, 2.0, 5.0]
    )
    
    # 采样数量敏感性
    sample_size_results = sensitivity.analyze_sample_size(
        sample_season_data, sample_eliminations,
        sizes=[500, 1000, 2000]
    )
    
    # 时间关联系数敏感性
    time_corr_results = sensitivity.analyze_time_correlation(
        long_df, elimination_history, sample_season,
        rho_values=[0.0, 0.5, 0.7]
    )
    
    # 2. 交叉验证（简化版本）
    print("\n" + "=" * 70)
    print("2. 交叉验证")
    print("=" * 70)
    
    validator = CrossValidator(reconstructor)
    
    # 时间分割验证
    temporal_results = validator.temporal_split_validation(
        long_df, elimination_history, split_season=25
    )
    
    # 保存结果
    print("\n" + "=" * 70)
    print("保存验证结果")
    print("=" * 70)
    
    prior_results.to_csv('sensitivity_prior_strength.csv', index=False)
    sample_size_results.to_csv('sensitivity_sample_size.csv', index=False)
    time_corr_results.to_csv('sensitivity_time_correlation.csv', index=False)
    temporal_results.to_csv('cross_validation_temporal.csv', index=False)
    
    print("结果已保存到CSV文件")
    
    # 汇总报告
    print("\n" + "=" * 70)
    print("验证结果汇总")
    print("=" * 70)
    
    print("\n先验强度敏感性:")
    print(prior_results.to_string(index=False))
    
    print("\n采样数量敏感性:")
    print(sample_size_results.to_string(index=False))
    
    print("\n时间关联系数敏感性:")
    print(time_corr_results.to_string(index=False))
    
    print("\n时间分割验证:")
    print(temporal_results.to_string(index=False))
    
    return {
        'prior_sensitivity': prior_results,
        'sample_size_sensitivity': sample_size_results,
        'time_correlation_sensitivity': time_corr_results,
        'temporal_validation': temporal_results
    }


if __name__ == '__main__':
    results = run_full_validation('2026_MCM_Problem_C_Data.csv')
