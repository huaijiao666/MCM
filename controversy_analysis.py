"""
争议案例深度分析模块
MCM 2026 Problem C - Dancing with the Stars

本模块对四个历史争议案例进行深入分析：
1. Jerry Rice (第2季)
2. Billy Ray Cyrus (第4季)
3. Bristol Palin (第11季)
4. Bobby Bones (第27季)

分析内容：
- 逆转阈值计算
- 方法敏感性分析
- 假设检验
- 粉丝支持度估计
"""

import numpy as np
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class ControversyAnalyzer:
    """
    争议案例分析器
    """
    
    def __init__(self, df, long_df, elimination_history, fan_vote_estimates):
        self.df = df
        self.long_df = long_df
        self.elimination_history = elimination_history
        self.fan_vote_estimates = fan_vote_estimates
        
        # 定义四个争议案例
        self.controversy_cases = [
            {
                'name': 'Jerry Rice',
                'season': 2,
                'issue': '5周最低评委分，最终获得亚军',
                'method_used': 'rank',
                'expected_outcome': '早期淘汰',
                'actual_placement': 2
            },
            {
                'name': 'Billy Ray Cyrus',
                'season': 4,
                'issue': '6周最低评委分，最终获得第5名',
                'method_used': 'percentage',
                'expected_outcome': '早期淘汰',
                'actual_placement': 5
            },
            {
                'name': 'Bristol Palin',
                'season': 11,
                'issue': '12次最低评委分（多周比赛），最终获得季军',
                'method_used': 'percentage',
                'expected_outcome': '中期淘汰',
                'actual_placement': 3
            },
            {
                'name': 'Bobby Bones',
                'season': 27,
                'issue': '持续低分但最终夺冠',
                'method_used': 'percentage',
                'expected_outcome': '前5名外',
                'actual_placement': 1
            }
        ]
    
    def get_season_method(self, season):
        """获取赛季使用的投票方法"""
        if season <= 2:
            return 'rank'
        elif season <= 27:
            return 'percentage'
        else:
            return 'rank_judges_save'
    
    def calculate_rank_score(self, judge_scores, fan_votes):
        """计算Rank方法得分"""
        from scipy import stats
        n = len(judge_scores)
        judge_ranks = stats.rankdata(-np.array(judge_scores), method='min')
        fan_ranks = stats.rankdata(-np.array(fan_votes), method='min')
        return judge_ranks + fan_ranks
    
    def calculate_percentage_score(self, judge_scores, fan_votes):
        """计算Percentage方法得分"""
        judge_total = sum(judge_scores)
        fan_total = sum(fan_votes)
        
        if judge_total == 0 or fan_total == 0:
            return np.zeros(len(judge_scores))
        
        judge_pct = np.array(judge_scores) / judge_total
        fan_pct = np.array(fan_votes) / fan_total
        
        return judge_pct + fan_pct
    
    def analyze_contestant_trajectory(self, name, season):
        """
        分析选手的完整比赛轨迹
        """
        print(f"\n{'='*60}")
        print(f"选手轨迹分析: {name} (第{season}季)")
        print('='*60)
        
        # 获取选手数据
        contestant_df = self.df[(self.df['celebrity_name'] == name) & 
                                (self.df['season'] == season)]
        
        if len(contestant_df) == 0:
            print(f"警告：未找到 {name} 的数据")
            return None
        
        contestant_long = self.long_df[(self.long_df['contestant'] == name) & 
                                        (self.long_df['season'] == season)]
        
        if len(contestant_long) == 0:
            print(f"警告：未找到 {name} 的长格式数据")
            return None
        
        # 基本信息
        row = contestant_df.iloc[0]
        placement = row['placement']
        
        print(f"\n基本信息:")
        print(f"  - 最终名次: 第{placement}名")
        print(f"  - 行业: {row['celebrity_industry']}")
        print(f"  - 年龄: {row['celebrity_age_during_season']}")
        print(f"  - 职业舞伴: {row['ballroom_partner']}")
        
        # 每周分析
        season_data = self.long_df[self.long_df['season'] == season]
        
        trajectory = []
        weeks_lowest = 0
        weeks_below_avg = 0
        
        for week in sorted(contestant_long['week'].unique()):
            week_data = season_data[season_data['week'] == week]
            contestant_week = contestant_long[contestant_long['week'] == week]
            
            if len(contestant_week) == 0:
                continue
            
            my_score = contestant_week['total_judge_score'].values[0]
            week_scores = week_data['total_judge_score'].values
            
            min_score = np.min(week_scores)
            avg_score = np.mean(week_scores)
            max_score = np.max(week_scores)
            
            is_lowest = (my_score == min_score)
            is_below_avg = (my_score < avg_score)
            
            if is_lowest:
                weeks_lowest += 1
            if is_below_avg:
                weeks_below_avg += 1
            
            # 获取估计的粉丝支持
            key = (season, week, name)
            if key in self.fan_vote_estimates:
                est_fan = self.fan_vote_estimates[key]
                fan_mean = est_fan.get('mean', est_fan.get('mean_fan_vote', 0))
                fan_std = est_fan.get('std', est_fan.get('std_fan_vote', 0))
            else:
                fan_mean = None
                fan_std = None
            
            trajectory.append({
                'week': week,
                'score': my_score,
                'min_score': min_score,
                'avg_score': avg_score,
                'max_score': max_score,
                'is_lowest': is_lowest,
                'is_below_avg': is_below_avg,
                'n_contestants': len(week_data),
                'est_fan_support': fan_mean,
                'fan_support_std': fan_std
            })
        
        trajectory_df = pd.DataFrame(trajectory)
        
        print(f"\n评委分统计:")
        print(f"  - 总比赛周数: {len(trajectory_df)}")
        print(f"  - 最低分周数: {weeks_lowest}")
        print(f"  - 低于均值周数: {weeks_below_avg}")
        print(f"  - 平均分: {trajectory_df['score'].mean():.2f}")
        print(f"  - 赛季平均分: {trajectory_df['avg_score'].mean():.2f}")
        print(f"  - 分差: {trajectory_df['score'].mean() - trajectory_df['avg_score'].mean():.2f}")
        
        if trajectory_df['est_fan_support'].notna().any():
            avg_fan = trajectory_df['est_fan_support'].mean()
            expected_fan = 1.0 / trajectory_df['n_contestants'].mean()
            print(f"\n估计粉丝支持:")
            print(f"  - 平均粉丝支持: {avg_fan:.4f}")
            print(f"  - 期望粉丝支持 (均匀): {expected_fan:.4f}")
            print(f"  - 粉丝支持倍数: {avg_fan/expected_fan:.2f}x")
        
        return trajectory_df
    
    def calculate_reversal_threshold(self, name, season, week):
        """
        计算逆转阈值
        
        定义：选手需要降低多少评委分才会被淘汰
        """
        season_data = self.long_df[(self.long_df['season'] == season) & 
                                   (self.long_df['week'] == week)]
        
        if len(season_data) < 2:
            return None
        
        contestants = season_data['contestant'].tolist()
        judge_scores = season_data['total_judge_score'].tolist()
        
        if name not in contestants:
            return None
        
        my_idx = contestants.index(name)
        my_score = judge_scores[my_idx]
        
        method = self.get_season_method(season)
        
        # 获取或估计粉丝投票
        fan_votes = []
        for c in contestants:
            key = (season, week, c)
            if key in self.fan_vote_estimates:
                fan_votes.append(self.fan_vote_estimates[key].get('mean', 1.0/len(contestants)))
            else:
                fan_votes.append(1.0 / len(contestants))
        
        fan_votes = np.array(fan_votes)
        fan_votes = fan_votes / fan_votes.sum()  # 归一化
        
        # 二分搜索找逆转阈值
        def would_be_eliminated(test_score):
            test_scores = judge_scores.copy()
            test_scores[my_idx] = test_score
            
            if method == 'rank':
                combined = self.calculate_rank_score(test_scores, fan_votes)
                return np.argmax(combined) == my_idx  # 排名和最大者被淘汰
            else:
                combined = self.calculate_percentage_score(test_scores, fan_votes)
                return np.argmin(combined) == my_idx  # 百分比最低者被淘汰
        
        # 首先检查当前是否会被淘汰
        if would_be_eliminated(my_score):
            return {'status': 'already_eliminated', 'threshold': 0}
        
        # 二分搜索
        low, high = 0, my_score
        
        while high - low > 0.1:
            mid = (low + high) / 2
            if would_be_eliminated(mid):
                low = mid
            else:
                high = mid
        
        threshold = my_score - high
        
        return {
            'status': 'safe',
            'current_score': my_score,
            'critical_score': high,
            'threshold': threshold,  # 需要降低的分数
            'percentage_drop': (threshold / my_score * 100) if my_score > 0 else 0
        }
    
    def method_sensitivity_analysis(self, name, season):
        """
        方法敏感性分析：如果使用另一种方法，结果会如何变化？
        """
        print(f"\n方法敏感性分析: {name}")
        print("-" * 40)
        
        actual_method = self.get_season_method(season)
        alternative_method = 'percentage' if actual_method == 'rank' else 'rank'
        
        season_data = self.long_df[self.long_df['season'] == season]
        contestant_data = season_data[season_data['contestant'] == name]
        
        results = []
        
        for week in sorted(contestant_data['week'].unique()):
            week_data = season_data[season_data['week'] == week]
            
            if len(week_data) < 2:
                continue
            
            contestants = week_data['contestant'].tolist()
            judge_scores = week_data['total_judge_score'].tolist()
            
            if name not in contestants:
                continue
            
            my_idx = contestants.index(name)
            
            # 获取粉丝投票估计
            fan_votes = []
            for c in contestants:
                key = (season, week, c)
                if key in self.fan_vote_estimates:
                    fan_votes.append(self.fan_vote_estimates[key].get('mean', 1.0/len(contestants)))
                else:
                    fan_votes.append(1.0 / len(contestants))
            
            fan_votes = np.array(fan_votes)
            fan_votes = fan_votes / fan_votes.sum()
            
            # 计算两种方法的结果
            rank_combined = self.calculate_rank_score(judge_scores, fan_votes)
            pct_combined = self.calculate_percentage_score(judge_scores, fan_votes)
            
            # 排名（得分越低/排名越小越好）
            if actual_method == 'rank':
                actual_rank = np.argsort(rank_combined)[my_idx] + 1
                alt_rank = np.argsort(-pct_combined)[my_idx] + 1
            else:
                actual_rank = np.argsort(-pct_combined)[my_idx] + 1
                alt_rank = np.argsort(rank_combined)[my_idx] + 1
            
            results.append({
                'week': week,
                'n_contestants': len(contestants),
                'actual_method_rank': actual_rank,
                'alternative_method_rank': alt_rank,
                'rank_difference': alt_rank - actual_rank,
                'would_be_eliminated_actual': actual_rank == len(contestants),
                'would_be_eliminated_alt': alt_rank == len(contestants)
            })
        
        results_df = pd.DataFrame(results)
        
        print(f"实际使用方法: {actual_method}")
        print(f"对比方法: {alternative_method}")
        print(f"\n每周排名对比:")
        print(results_df[['week', 'n_contestants', 'actual_method_rank', 
                         'alternative_method_rank', 'rank_difference']].to_string(index=False))
        
        # 统计
        n_better = (results_df['rank_difference'] < 0).sum()
        n_worse = (results_df['rank_difference'] > 0).sum()
        n_same = (results_df['rank_difference'] == 0).sum()
        
        print(f"\n如果使用 {alternative_method} 方法:")
        print(f"  - 排名更好的周数: {n_better}")
        print(f"  - 排名更差的周数: {n_worse}")
        print(f"  - 排名相同的周数: {n_same}")
        
        return results_df
    
    def minimum_fan_support_analysis(self, name, season, week):
        """
        最低可行粉丝支持度分析
        
        计算：保证不被淘汰所需的最小粉丝投票比例
        """
        season_data = self.long_df[(self.long_df['season'] == season) & 
                                   (self.long_df['week'] == week)]
        
        if len(season_data) < 2:
            return None
        
        contestants = season_data['contestant'].tolist()
        judge_scores = season_data['total_judge_score'].tolist()
        
        if name not in contestants:
            return None
        
        my_idx = contestants.index(name)
        n = len(contestants)
        method = self.get_season_method(season)
        
        # 二分搜索找最低粉丝支持
        def would_survive(my_fan_pct):
            # 假设其他人平分剩余投票
            fan_votes = np.ones(n) * (1 - my_fan_pct) / (n - 1)
            fan_votes[my_idx] = my_fan_pct
            
            if method == 'rank':
                combined = self.calculate_rank_score(judge_scores, fan_votes)
                return np.argmax(combined) != my_idx
            else:
                combined = self.calculate_percentage_score(judge_scores, fan_votes)
                return np.argmin(combined) != my_idx
        
        # 二分搜索
        low, high = 0.001, 0.999
        
        while high - low > 0.001:
            mid = (low + high) / 2
            if would_survive(mid):
                high = mid
            else:
                low = mid
        
        return {
            'minimum_fan_support': high,
            'uniform_fan_support': 1.0 / n,
            'support_multiplier': high / (1.0 / n)
        }
    
    def full_case_analysis(self, case):
        """
        完整的案例分析
        """
        name = case['name']
        season = case['season']
        
        print("\n" + "=" * 70)
        print(f"深度案例分析: {name} (第{season}季)")
        print("=" * 70)
        print(f"\n背景: {case['issue']}")
        print(f"实际名次: 第{case['actual_placement']}名")
        print(f"使用方法: {case['method_used']}")
        
        # 1. 轨迹分析
        trajectory = self.analyze_contestant_trajectory(name, season)
        
        # 2. 逆转阈值分析
        print(f"\n逆转阈值分析:")
        print("-" * 40)
        
        if trajectory is not None:
            thresholds = []
            for _, row in trajectory.iterrows():
                week = int(row['week'])
                threshold = self.calculate_reversal_threshold(name, season, week)
                if threshold:
                    thresholds.append({
                        'week': week,
                        **threshold
                    })
            
            if thresholds:
                threshold_df = pd.DataFrame(thresholds)
                if 'threshold' in threshold_df.columns:
                    print(threshold_df[['week', 'current_score', 'critical_score', 
                                       'threshold', 'percentage_drop']].to_string(index=False))
                    
                    avg_threshold = threshold_df['threshold'].mean()
                    print(f"\n平均逆转阈值: {avg_threshold:.2f}分")
                    print(f"解释: 平均需要评委分降低 {avg_threshold:.2f} 分才会被淘汰")
        
        # 3. 方法敏感性
        sensitivity = self.method_sensitivity_analysis(name, season)
        
        # 4. 最低粉丝支持
        print(f"\n最低可行粉丝支持分析:")
        print("-" * 40)
        
        if trajectory is not None:
            min_supports = []
            for _, row in trajectory.iterrows():
                week = int(row['week'])
                support = self.minimum_fan_support_analysis(name, season, week)
                if support:
                    min_supports.append({
                        'week': week,
                        **support
                    })
            
            if min_supports:
                support_df = pd.DataFrame(min_supports)
                print(support_df.to_string(index=False))
                
                avg_min_support = support_df['minimum_fan_support'].mean()
                avg_uniform = support_df['uniform_fan_support'].mean()
                print(f"\n平均最低所需支持: {avg_min_support:.4f} ({avg_min_support/avg_uniform:.2f}x 均匀水平)")
        
        return {
            'trajectory': trajectory,
            'sensitivity': sensitivity,
            'name': name,
            'season': season
        }
    
    def analyze_all_cases(self):
        """
        分析所有争议案例
        """
        results = {}
        
        for case in self.controversy_cases:
            result = self.full_case_analysis(case)
            results[case['name']] = result
        
        return results
    
    def generate_comparison_summary(self):
        """
        生成案例对比汇总
        """
        print("\n" + "=" * 70)
        print("争议案例对比汇总")
        print("=" * 70)
        
        summary_data = []
        
        for case in self.controversy_cases:
            name = case['name']
            season = case['season']
            
            # 获取选手数据
            contestant_long = self.long_df[(self.long_df['contestant'] == name) & 
                                           (self.long_df['season'] == season)]
            
            if len(contestant_long) == 0:
                continue
            
            season_data = self.long_df[self.long_df['season'] == season]
            
            # 计算统计
            weeks_lowest = 0
            total_weeks = len(contestant_long)
            avg_score = contestant_long['total_judge_score'].mean()
            
            for week in contestant_long['week'].unique():
                week_data = season_data[season_data['week'] == week]
                my_score = contestant_long[contestant_long['week'] == week]['total_judge_score'].values[0]
                if my_score == week_data['total_judge_score'].min():
                    weeks_lowest += 1
            
            season_avg = season_data.groupby('week')['total_judge_score'].mean().mean()
            
            # 估计粉丝支持
            fan_supports = []
            for week in contestant_long['week'].unique():
                key = (season, int(week), name)
                if key in self.fan_vote_estimates:
                    fan_supports.append(self.fan_vote_estimates[key].get('mean', 0))
            
            avg_fan_support = np.mean(fan_supports) if fan_supports else None
            
            summary_data.append({
                '选手': name,
                '赛季': season,
                '最终名次': case['actual_placement'],
                '比赛周数': total_weeks,
                '最低分周数': weeks_lowest,
                '平均评委分': round(avg_score, 2),
                '赛季平均分': round(season_avg, 2),
                '分差': round(avg_score - season_avg, 2),
                '使用方法': case['method_used'],
                '估计粉丝支持': round(avg_fan_support, 4) if avg_fan_support else 'N/A'
            })
        
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))
        
        return summary_df


def run_controversy_analysis(filepath):
    """
    运行完整的争议案例分析
    """
    print("=" * 70)
    print("争议案例深度分析")
    print("=" * 70)
    
    # 加载数据
    from dwts_analysis import (load_and_clean_data, convert_to_long_format, 
                               extract_elimination_history, monte_carlo_fan_vote_reconstruction)
    
    df, judge_cols = load_and_clean_data(filepath)
    long_df = convert_to_long_format(df, judge_cols)
    elimination_history = extract_elimination_history(df, judge_cols)
    
    # 重构粉丝投票
    print("\n重构粉丝投票估计...")
    fan_vote_estimates = monte_carlo_fan_vote_reconstruction(
        long_df, elimination_history, n_samples=3000
    )
    
    # 创建分析器
    analyzer = ControversyAnalyzer(df, long_df, elimination_history, fan_vote_estimates)
    
    # 分析所有案例
    results = analyzer.analyze_all_cases()
    
    # 生成对比汇总
    summary = analyzer.generate_comparison_summary()
    
    # 保存结果
    summary.to_csv('controversy_summary.csv', index=False)
    print("\n结果已保存到 controversy_summary.csv")
    
    return {
        'results': results,
        'summary': summary,
        'analyzer': analyzer
    }


if __name__ == '__main__':
    results = run_controversy_analysis('2026_MCM_Problem_C_Data.csv')
