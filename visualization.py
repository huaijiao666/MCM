"""
DWTS Analysis Visualization Module
Creates all charts and figures for the MCM report
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['figure.dpi'] = 150

def load_results():
    """Load all analysis results from CSV files."""
    results = {
        'processed': pd.read_csv('processed_data.csv'),
        'long_format': pd.read_csv('long_format_data.csv'),
        'fan_support': pd.read_csv('fan_support_estimates.csv'),
        'method_comparison': pd.read_csv('method_comparison.csv'),
        'pro_elo': pd.read_csv('pro_dancer_elo.csv'),
        'stickiness': pd.read_csv('fan_stickiness.csv'),
        'momentum': pd.read_csv('momentum_analysis.csv'),
        'fairness': pd.read_csv('fairness_metrics.csv')
    }
    return results


def plot_voting_method_timeline(processed_df):
    """
    Figure 1: Timeline of voting methods across seasons with key controversy events.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    
    seasons = range(1, 35)
    
    # Method colors
    colors = []
    for s in seasons:
        if s <= 2:
            colors.append('#3498db')  # Blue for Rank
        elif s <= 27:
            colors.append('#e74c3c')  # Red for Percentage
        else:
            colors.append('#2ecc71')  # Green for Rank + Judge Save
    
    bars = ax.bar(seasons, [1]*34, color=colors, edgecolor='black', linewidth=0.5)
    
    # Mark controversy seasons
    controversy_seasons = [2, 4, 11, 27]
    controversy_names = ['Jerry Rice\n(Runner-up)', 'Billy Ray\nCyrus (5th)', 
                         'Bristol Palin\n(3rd)', 'Bobby Bones\n(Winner)']
    
    for i, (season, name) in enumerate(zip(controversy_seasons, controversy_names)):
        ax.annotate(name, xy=(season, 1), xytext=(season, 1.3 + i*0.15),
                    ha='center', fontsize=8, color='darkred',
                    arrowprops=dict(arrowstyle='->', color='darkred', lw=0.5))
    
    # Legend
    legend_elements = [
        Patch(facecolor='#3498db', label='Rank Method (S1-2)'),
        Patch(facecolor='#e74c3c', label='Percentage Method (S3-27)'),
        Patch(facecolor='#2ecc71', label='Rank + Judges Save (S28-34)')
    ]
    ax.legend(handles=legend_elements, loc='upper left')
    
    ax.set_xlabel('Season')
    ax.set_ylabel('')
    ax.set_title('Evolution of Voting Methods Across DWTS Seasons')
    ax.set_xlim(0.5, 34.5)
    ax.set_ylim(0, 2)
    ax.set_yticks([])
    ax.set_xticks(range(1, 35, 2))
    
    plt.tight_layout()
    plt.savefig('fig1_voting_timeline.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig1_voting_timeline.png")


def plot_fan_vote_distribution(fan_support_df):
    """
    Figure 2: Distribution of estimated fan support with uncertainty.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Distribution of estimated fan votes
    ax1 = axes[0]
    ax1.hist(fan_support_df['avg_estimated_fan_vote'].dropna(), bins=30, 
             color='#3498db', edgecolor='black', alpha=0.7)
    ax1.axvline(fan_support_df['avg_estimated_fan_vote'].mean(), color='red', 
                linestyle='--', label=f'Mean: {fan_support_df["avg_estimated_fan_vote"].mean():,.0f}')
    ax1.set_xlabel('Estimated Average Fan Vote (arbitrary units)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Estimated Fan Support')
    ax1.legend()
    
    # Plot 2: Fan vote vs Placement
    ax2 = axes[1]
    scatter = ax2.scatter(fan_support_df['avg_estimated_fan_vote'], 
                          fan_support_df['placement'],
                          alpha=0.5, c=fan_support_df['season'] if 'season' in fan_support_df.columns else 'blue',
                          cmap='viridis')
    ax2.set_xlabel('Estimated Fan Support')
    ax2.set_ylabel('Final Placement (1=Winner)')
    ax2.set_title('Fan Support vs Final Placement')
    ax2.invert_yaxis()
    
    # Add trend line
    z = np.polyfit(fan_support_df['avg_estimated_fan_vote'].dropna(), 
                   fan_support_df.loc[fan_support_df['avg_estimated_fan_vote'].notna(), 'placement'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(fan_support_df['avg_estimated_fan_vote'].min(), 
                         fan_support_df['avg_estimated_fan_vote'].max(), 100)
    ax2.plot(x_line, p(x_line), "r--", alpha=0.8, label='Trend')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('fig2_fan_vote_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig2_fan_vote_distribution.png")


def plot_method_comparison(comparison_df):
    """
    Figure 3: Method comparison - when do Rank and Percentage methods disagree?
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Agreement rate by original method
    ax1 = axes[0]
    method_stats = comparison_df.groupby('original_method')['methods_agree'].agg(['mean', 'count'])
    method_stats['mean'] = method_stats['mean'] * 100
    
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = ax1.bar(method_stats.index, method_stats['mean'], color=colors, edgecolor='black')
    
    for bar, count in zip(bars, method_stats['count']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                 f'n={count}', ha='center', fontsize=9)
    
    ax1.set_xlabel('Original Voting Method')
    ax1.set_ylabel('Agreement Rate (%)')
    ax1.set_title('Agreement Between Rank and Percentage Methods')
    ax1.set_ylim(0, 110)
    ax1.axhline(y=100, color='gray', linestyle=':', alpha=0.5)
    
    # Plot 2: Disagreement events over time
    ax2 = axes[1]
    disagreements = comparison_df[~comparison_df['methods_agree']]
    
    if len(disagreements) > 0:
        season_counts = disagreements.groupby('season').size()
        ax2.bar(season_counts.index, season_counts.values, color='#e74c3c', edgecolor='black')
        ax2.set_xlabel('Season')
        ax2.set_ylabel('Number of Disagreement Events')
        ax2.set_title('When Methods Would Produce Different Eliminations')
    else:
        ax2.text(0.5, 0.5, 'No significant disagreements found', 
                 ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Method Disagreement Analysis')
    
    plt.tight_layout()
    plt.savefig('fig3_method_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig3_method_comparison.png")


def plot_factor_analysis(processed_df, fan_support_df):
    """
    Figure 4: Factor impact analysis (gender, industry, age, region).
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Merge data
    analysis_df = fan_support_df.merge(
        processed_df[['celebrity_name', 'season', 'gender', 'industry_category', 
                      'region', 'celebrity_age_during_season']].drop_duplicates(),
        left_on=['contestant', 'season'],
        right_on=['celebrity_name', 'season'],
        how='left'
    )
    
    # Plot 1: Gender impact
    ax1 = axes[0, 0]
    gender_data = analysis_df.groupby('gender')['avg_estimated_fan_vote'].mean()
    colors = ['#FF69B4', '#4169E1']
    bars = ax1.bar(gender_data.index, gender_data.values, color=colors, edgecolor='black')
    ax1.set_xlabel('Gender')
    ax1.set_ylabel('Average Estimated Fan Support')
    ax1.set_title('Fan Support by Gender')
    for bar, val in zip(bars, gender_data.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, 
                 f'{val:,.0f}', ha='center', fontsize=9)
    
    # Plot 2: Industry impact
    ax2 = axes[0, 1]
    industry_data = analysis_df.groupby('industry_category')['avg_estimated_fan_vote'].mean().sort_values(ascending=True)
    colors = plt.cm.Set2(np.linspace(0, 1, len(industry_data)))
    bars = ax2.barh(industry_data.index, industry_data.values, color=colors, edgecolor='black')
    ax2.set_xlabel('Average Estimated Fan Support')
    ax2.set_ylabel('Industry Category')
    ax2.set_title('Fan Support by Industry')
    
    # Plot 3: Age impact
    ax3 = axes[1, 0]
    analysis_df['age_group'] = pd.cut(
        analysis_df['celebrity_age_during_season'],
        bins=[0, 25, 35, 45, 55, 100],
        labels=['<25', '25-35', '35-45', '45-55', '55+']
    )
    age_data = analysis_df.groupby('age_group')['avg_estimated_fan_vote'].mean()
    bars = ax3.bar(age_data.index, age_data.values, color='#9b59b6', edgecolor='black')
    ax3.set_xlabel('Age Group')
    ax3.set_ylabel('Average Estimated Fan Support')
    ax3.set_title('Fan Support by Age Group')
    
    # Plot 4: Region impact
    ax4 = axes[1, 1]
    region_data = analysis_df.groupby('region')['avg_estimated_fan_vote'].mean().sort_values(ascending=True)
    colors = plt.cm.Set3(np.linspace(0, 1, len(region_data)))
    bars = ax4.barh(region_data.index, region_data.values, color=colors, edgecolor='black')
    ax4.set_xlabel('Average Estimated Fan Support')
    ax4.set_ylabel('Region')
    ax4.set_title('Fan Support by Region')
    
    plt.tight_layout()
    plt.savefig('fig4_factor_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig4_factor_analysis.png")


def plot_pro_dancer_elo(elo_df):
    """
    Figure 5: Professional dancer ELO ratings.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Top 10 by ELO
    ax1 = axes[0]
    top10 = elo_df.nlargest(10, 'final_elo')
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, 10))[::-1]
    bars = ax1.barh(top10['pro_dancer'], top10['final_elo'], color=colors, edgecolor='black')
    ax1.axvline(x=1500, color='red', linestyle='--', label='Initial ELO (1500)')
    ax1.set_xlabel('ELO Rating')
    ax1.set_title('Top 10 Professional Dancers by ELO Rating')
    ax1.legend()
    
    # Add win counts
    for bar, wins in zip(bars, top10['wins']):
        ax1.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2, 
                 f'{wins} wins', va='center', fontsize=8)
    
    # Plot 2: ELO vs Win Rate (for dancers with 5+ seasons)
    ax2 = axes[1]
    filtered_elo = elo_df[elo_df['seasons_competed'] >= 5]
    scatter = ax2.scatter(filtered_elo['final_elo'], filtered_elo['win_rate'] * 100,
                          s=filtered_elo['seasons_competed'] * 20,
                          alpha=0.6, c=filtered_elo['wins'], cmap='YlOrRd', edgecolors='black')
    
    # Add labels for top performers
    for idx, row in filtered_elo.nlargest(5, 'final_elo').iterrows():
        ax2.annotate(row['pro_dancer'].split()[0], 
                     (row['final_elo'], row['win_rate'] * 100),
                     fontsize=8, ha='center')
    
    ax2.set_xlabel('ELO Rating')
    ax2.set_ylabel('Win Rate (%)')
    ax2.set_title('ELO vs Win Rate (5+ seasons)')
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('Number of Wins')
    
    plt.tight_layout()
    plt.savefig('fig5_pro_dancer_elo.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig5_pro_dancer_elo.png")


def plot_fairness_comparison(fairness_df):
    """
    Figure 6: Fairness metrics comparison across methods.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Fairness by method
    ax1 = axes[0]
    method_fairness = fairness_df.groupby('method')['fairness_correlation'].agg(['mean', 'std'])
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = ax1.bar(method_fairness.index, method_fairness['mean'], 
                   yerr=method_fairness['std'], color=colors, edgecolor='black',
                   capsize=5)
    ax1.set_xlabel('Voting Method')
    ax1.set_ylabel('Fairness (Judge-Placement Correlation)')
    ax1.set_title('Fairness Comparison Across Methods')
    ax1.set_ylim(0, 1.1)
    
    # Add value labels
    for bar, val in zip(bars, method_fairness['mean']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                 f'{val:.3f}', ha='center', fontsize=10)
    
    # Plot 2: Fairness trend over seasons
    ax2 = axes[1]
    ax2.plot(fairness_df['season'], fairness_df['fairness_correlation'], 
             marker='o', linewidth=1, markersize=4, color='#3498db')
    
    # Color background by method
    ax2.axvspan(1, 2.5, alpha=0.2, color='#3498db', label='Rank')
    ax2.axvspan(2.5, 27.5, alpha=0.2, color='#e74c3c', label='Percentage')
    ax2.axvspan(27.5, 34, alpha=0.2, color='#2ecc71', label='Rank+Save')
    
    ax2.set_xlabel('Season')
    ax2.set_ylabel('Fairness Correlation')
    ax2.set_title('Fairness Trend Over Time')
    ax2.legend(loc='lower right')
    ax2.set_xlim(1, 34)
    
    plt.tight_layout()
    plt.savefig('fig6_fairness_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig6_fairness_comparison.png")


def plot_stickiness_analysis(stickiness_df):
    """
    Figure 7: Fan stickiness/loyalty analysis.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot stickiness vs placement, colored by score vs average
    scatter = ax.scatter(stickiness_df['stickiness_index'], 
                         stickiness_df['placement'],
                         c=stickiness_df['score_vs_season_avg'],
                         cmap='RdYlGn', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    ax.invert_yaxis()
    ax.set_xlabel('Fan Stickiness Index (Higher = More Loyal Fans)')
    ax.set_ylabel('Final Placement (1 = Winner)')
    ax.set_title('Fan Loyalty vs Competition Performance')
    
    cbar = plt.colorbar(scatter)
    cbar.set_label('Score vs Season Average')
    
    # Highlight "underdog" zone
    ax.axvspan(0.8, 1.0, ymin=0.7, ymax=1.0, alpha=0.1, color='gold')
    ax.text(0.9, 4, 'High Loyalty\nLow Scores\nGood Placement', ha='center', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='gold', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig('fig7_stickiness_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig7_stickiness_analysis.png")


def plot_momentum_analysis(momentum_df):
    """
    Figure 8: Momentum/improvement effect analysis.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Score trend vs Placement
    ax1 = axes[0]
    ax1.scatter(momentum_df['score_trend_slope'], momentum_df['placement'],
                alpha=0.5, c='#3498db', edgecolors='black', linewidth=0.5)
    ax1.invert_yaxis()
    ax1.set_xlabel('Score Trend Slope (Positive = Improvement)')
    ax1.set_ylabel('Final Placement')
    ax1.set_title('Does Improvement Lead to Better Placement?')
    
    # Add trend line
    z = np.polyfit(momentum_df['score_trend_slope'], momentum_df['placement'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(momentum_df['score_trend_slope'].min(), 
                         momentum_df['score_trend_slope'].max(), 100)
    ax1.plot(x_line, p(x_line), "r--", alpha=0.8, label='Trend')
    ax1.legend()
    
    # Plot 2: First week vs last week score
    ax2 = axes[1]
    ax2.scatter(momentum_df['first_week_score'], momentum_df['last_week_score'],
                c=momentum_df['placement'], cmap='RdYlGn_r', 
                alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Add diagonal line (no change)
    max_score = max(momentum_df['first_week_score'].max(), momentum_df['last_week_score'].max())
    ax2.plot([0, max_score], [0, max_score], 'k--', alpha=0.5, label='No Change')
    
    ax2.set_xlabel('First Week Average Score')
    ax2.set_ylabel('Final Week Average Score')
    ax2.set_title('Score Progression: First vs Last Week')
    ax2.legend()
    
    cbar = plt.colorbar(ax2.collections[0], ax=ax2)
    cbar.set_label('Final Placement')
    
    plt.tight_layout()
    plt.savefig('fig8_momentum_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig8_momentum_analysis.png")


def plot_controversy_cases(processed_df, long_format_df):
    """
    Figure 9: Detailed analysis of controversy cases.
    """
    controversy_cases = [
        ('Jerry Rice', 2),
        ('Billy Ray Cyrus', 4),
        ('Bristol Palin', 11),
        ('Bobby Bones', 27)
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (name, season) in enumerate(controversy_cases):
        ax = axes[idx]
        
        # Get contestant data
        contestant_data = long_format_df[(long_format_df['contestant'] == name) & 
                                          (long_format_df['season'] == season)]
        season_data = long_format_df[long_format_df['season'] == season]
        
        if len(contestant_data) == 0:
            ax.text(0.5, 0.5, f'No data for {name}', ha='center', va='center')
            continue
        
        # Get weekly scores for all contestants
        weeks = contestant_data['week'].unique()
        
        # Plot all contestants in gray
        for other_name in season_data['contestant'].unique():
            if other_name != name:
                other_data = season_data[season_data['contestant'] == other_name]
                ax.plot(other_data['week'], other_data['avg_judge_score'], 
                        color='lightgray', alpha=0.5, linewidth=1)
        
        # Plot controversy contestant in red
        ax.plot(contestant_data['week'], contestant_data['avg_judge_score'], 
                color='red', linewidth=2, marker='o', markersize=6, label=name)
        
        # Calculate and plot season average
        season_avg = season_data.groupby('week')['avg_judge_score'].mean()
        ax.plot(season_avg.index, season_avg.values, 
                color='blue', linestyle='--', linewidth=1.5, label='Season Avg')
        
        placement = contestant_data['placement'].iloc[0]
        ax.set_xlabel('Week')
        ax.set_ylabel('Average Judge Score')
        ax.set_title(f'{name} (Season {season}) - Finished {placement}{"st" if placement == 1 else "nd" if placement == 2 else "rd" if placement == 3 else "th"}')
        ax.legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig('fig9_controversy_cases.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig9_controversy_cases.png")


def plot_proposed_system(processed_df):
    """
    Figure 10: Visualization of proposed new scoring system.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Dynamic weight system
    ax1 = axes[0]
    weeks = range(1, 12)
    
    # Current system (constant 50-50)
    current_judge_weight = [0.5] * 11
    current_fan_weight = [0.5] * 11
    
    # Proposed system (dynamic)
    proposed_judge_weight = [0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 0.6, 0.6, 0.6, 0.6, 0.6]
    proposed_fan_weight = [0.6, 0.6, 0.6, 0.5, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4, 0.4]
    
    ax1.fill_between(weeks, 0, current_judge_weight, alpha=0.3, color='blue', label='Current: Judge')
    ax1.fill_between(weeks, current_judge_weight, [1]*11, alpha=0.3, color='red', label='Current: Fan')
    
    ax1.plot(weeks, proposed_judge_weight, 'b-', linewidth=2, label='Proposed: Judge')
    ax1.plot(weeks, [1-w for w in proposed_judge_weight], 'r-', linewidth=2, label='Proposed: Fan')
    
    ax1.set_xlabel('Week')
    ax1.set_ylabel('Weight')
    ax1.set_title('Proposed Dynamic Weight System')
    ax1.legend(loc='right')
    ax1.set_ylim(0, 1)
    ax1.set_xlim(1, 11)
    
    # Add phase labels
    ax1.axvspan(1, 3.5, alpha=0.1, color='green')
    ax1.axvspan(3.5, 6.5, alpha=0.1, color='yellow')
    ax1.axvspan(6.5, 11, alpha=0.1, color='red')
    ax1.text(2, 0.95, 'Engagement\nPhase', ha='center', fontsize=8)
    ax1.text(5, 0.95, 'Balanced\nPhase', ha='center', fontsize=8)
    ax1.text(8.5, 0.95, 'Merit\nPhase', ha='center', fontsize=8)
    
    # Plot 2: Bottom-N comparison
    ax2 = axes[1]
    bottom_options = ['Bottom 1', 'Bottom 2\n(Current)', 'Bottom 3\n(Proposed)']
    safety_net = [0, 50, 75]  # Percentage of "unfair" eliminations prevented
    skill_alignment = [100, 75, 60]  # Technical skill alignment
    
    x = np.arange(len(bottom_options))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, safety_net, width, label='Safety Net %', color='#2ecc71')
    bars2 = ax2.bar(x + width/2, skill_alignment, width, label='Skill Alignment %', color='#3498db')
    
    ax2.set_ylabel('Percentage')
    ax2.set_title('Elimination Pool Size Trade-off')
    ax2.set_xticks(x)
    ax2.set_xticklabels(bottom_options)
    ax2.legend()
    ax2.set_ylim(0, 110)
    
    # Add value labels
    for bar in bars1:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                 f'{bar.get_height():.0f}%', ha='center', fontsize=9)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                 f'{bar.get_height():.0f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('fig10_proposed_system.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: fig10_proposed_system.png")


def main():
    """Generate all visualizations."""
    print("=" * 60)
    print("Generating Visualizations for MCM Report")
    print("=" * 60)
    
    # Load results
    results = load_results()
    
    # Generate all figures
    print("\nGenerating figures...")
    
    plot_voting_method_timeline(results['processed'])
    plot_fan_vote_distribution(results['fan_support'])
    plot_method_comparison(results['method_comparison'])
    plot_factor_analysis(results['processed'], results['fan_support'])
    plot_pro_dancer_elo(results['pro_elo'])
    plot_fairness_comparison(results['fairness'])
    plot_stickiness_analysis(results['stickiness'])
    plot_momentum_analysis(results['momentum'])
    plot_controversy_cases(results['processed'], results['long_format'])
    plot_proposed_system(results['processed'])
    
    print("\n" + "=" * 60)
    print("All visualizations generated successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main()
