"""
Dancing with the Stars (DWTS) - MCM 2026 Problem C Analysis
Complete implementation of the Master Execution Plan

This script implements:
1. Data cleaning and preprocessing
2. Feature engineering (gender inference, industry aggregation, region grouping)
3. Fan vote reconstruction model (Monte Carlo + Bayesian)
4. Method comparison (Rank vs Percentage)
5. Controversy case analysis
6. Factor analysis and Pro dancer ELO rating
7. Fairness optimization and policy recommendations
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PHASE 1: DATA UNDERSTANDING & PREPROCESSING
# ============================================================================

def load_and_clean_data(filepath):
    """
    Load the DWTS data and perform initial cleaning.
    Handles N/A values and 0 scores for eliminated contestants.
    """
    print("=" * 60)
    print("PHASE 1: Data Understanding & Preprocessing")
    print("=" * 60)
    
    # Load the data
    df = pd.read_csv(filepath)
    print(f"\nLoaded data: {len(df)} contestants across {df['season'].nunique()} seasons")
    
    # Get all judge score columns
    judge_cols = [col for col in df.columns if 'judge' in col.lower() and 'score' in col.lower()]
    print(f"Found {len(judge_cols)} judge score columns")
    
    # Replace 'N/A' strings with NaN
    for col in judge_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Basic statistics
    print(f"\nData Summary:")
    print(f"  - Seasons: {df['season'].min()} to {df['season'].max()}")
    print(f"  - Total contestants: {len(df)}")
    print(f"  - Unique industries: {df['celebrity_industry'].nunique()}")
    print(f"  - Unique pro dancers: {df['ballroom_partner'].nunique()}")
    
    return df, judge_cols


def convert_to_long_format(df, judge_cols):
    """
    Convert wide format to long format (star, week, judge_scores[], eliminated_flag).
    """
    print("\n--- Converting to Long Format ---")
    
    # Extract week numbers from column names
    weeks = set()
    for col in judge_cols:
        # Extract week number from column name like 'week1_judge1_score'
        parts = col.split('_')
        if 'week' in parts[0]:
            week_num = int(parts[0].replace('week', ''))
            weeks.add(week_num)
    
    max_week = max(weeks)
    print(f"Maximum weeks in data: {max_week}")
    
    long_records = []
    
    for idx, row in df.iterrows():
        contestant = row['celebrity_name']
        season = row['season']
        placement = row['placement']
        
        for week in range(1, max_week + 1):
            # Get all judge scores for this week
            week_scores = []
            for judge in range(1, 5):  # Up to 4 judges
                col_name = f'week{week}_judge{judge}_score'
                if col_name in df.columns:
                    score = row[col_name]
                    if pd.notna(score):
                        week_scores.append(score)
            
            if week_scores:
                total_score = sum(week_scores)
                avg_score = np.mean(week_scores)
                num_judges = len(week_scores)
                
                # Determine if eliminated this week
                # 0 scores indicate elimination in previous week
                eliminated = all(s == 0 for s in week_scores) if week_scores else True
                
                if not eliminated or week == 1:  # Keep week 1 even if scores look weird
                    # Check if actually eliminated (scores become 0)
                    if total_score == 0 and week > 1:
                        continue
                    
                    long_records.append({
                        'contestant': contestant,
                        'season': season,
                        'week': week,
                        'total_judge_score': total_score,
                        'avg_judge_score': avg_score,
                        'num_judges': num_judges,
                        'placement': placement,
                        'industry': row['celebrity_industry'],
                        'age': row['celebrity_age_during_season'],
                        'homestate': row['celebrity_homestate'],
                        'homecountry': row['celebrity_homecountry/region'],
                        'pro_partner': row['ballroom_partner']
                    })
    
    long_df = pd.DataFrame(long_records)
    print(f"Long format records: {len(long_df)}")
    
    return long_df


def extract_elimination_history(df, judge_cols):
    """
    Extract the elimination history for each season.
    Returns a dict: season -> [(week, eliminated_contestant), ...]
    """
    print("\n--- Extracting Elimination History ---")
    
    elimination_history = defaultdict(list)
    
    for season in df['season'].unique():
        season_df = df[df['season'] == season].copy()
        
        # For each contestant, find the week they were eliminated
        for idx, row in season_df.iterrows():
            result = row['results']
            contestant = row['celebrity_name']
            
            if 'Eliminated' in str(result):
                # Extract week number from result like "Eliminated Week 3"
                try:
                    week = int(result.split('Week')[-1].strip())
                    elimination_history[season].append((week, contestant))
                except:
                    pass
            elif 'Withdrew' in str(result):
                # Handle withdrawals separately
                pass
    
    # Sort eliminations by week for each season
    for season in elimination_history:
        elimination_history[season].sort(key=lambda x: x[0])
    
    total_eliminations = sum(len(v) for v in elimination_history.values())
    print(f"Total elimination events extracted: {total_eliminations}")
    
    return elimination_history


# ============================================================================
# PHASE 1.2: FEATURE ENGINEERING
# ============================================================================

def infer_gender(df):
    """
    Infer gender based on:
    1. Name-based heuristics
    2. Cross-reference with ballroom partner (opposite-sex pairing rule)
    """
    print("\n--- Inferring Gender ---")
    
    # Known female first names (common in the dataset)
    female_names = {
        'kelly', 'rachel', 'trista', 'tatum', 'tia', 'lisa', 'stacy', 'giselle',
        'shanna', 'willa', 'sara', 'vivica', 'monique', 'cheryl', 'sabrina',
        'jennie', 'josie', 'marie', 'jane', 'kristi', 'monica', 'cloris', 'susan',
        'misty', 'toni', 'kim', 'brooke', 'denise', 'holly', 'melissa', 'debi',
        'joanna', 'kathy', 'macy', 'kelly', 'natalie', 'shannen', 'niecy', 'pamela',
        'erin', 'kate', 'florence', 'jennifer', 'margaret', 'brandy', 'audrina',
        'bristol', 'chelsea', 'kirstie', 'petra', 'wendy', 'kendra', 'elisabetta',
        'ricki', 'hope', 'chynna', 'kristin', 'nancy', 'sherri', 'martina',
        'maria', 'sabrina', 'dorothy', 'alexandra', 'zendaya', 'wynonna', 'kellie',
        'lisa', 'valerie', 'elizabeth', 'leah', 'amber', 'christina', 'nicole',
        'bethany', 'sadie', 'suzanne', 'willow', 'nastia', 'charlotte', 'patti',
        'alexa', 'chaka', 'tamar', 'bindi', 'paula', 'mischa', 'jodie', 'paige',
        'ginger', 'marla', 'maureen', 'marilu', 'laurie', 'jana', 'terra', 'charo',
        'heather', 'simone', 'erika', 'normani', 'sasha', 'victoria', 'barbara',
        'lindsey', 'debbie', 'vanessa', 'jamie', 'arike', 'jennie', 'mirai', 'tonya',
        'evanna', 'mary', 'danelle', 'nikki', 'tinashe', 'alexis', 'kate', 'sailor',
        'mary', 'lauren', 'ally', 'jenna', 'hannah', 'anne', 'chrishell', 'skai',
        'justina', 'kaitlyn', 'carole', 'monica', 'jeannie', 'melora', 'suni',
        'melanie', 'olivia', 'jojo', 'christine', 'kenya', 'amanda', 'cheryl',
        'selma', 'heidi', 'charli', 'teresa', 'shangela', 'gabby', 'jamie', 'mira',
        'alyson', 'xochitl', 'tori', 'chandler', 'ilona', 'anna', 'brooks', 'phaedra',
        'jenn', 'charity', 'ariana', 'danielle', 'elaine', 'jordan', 'hilaria',
        'lauren', 'alix', 'jen', 'whitney'
    }
    
    # Known male first names
    male_names = {
        'john', 'joey', 'evander', 'jerry', 'drew', 'kenny', 'master', 'george',
        'harry', 'mario', 'emmitt', 'tucker', 'ian', 'clyde', 'apolo', 'billy',
        'joey', 'cameron', 'helio', 'wayne', 'mark', 'cristian', 'steve', 'penn',
        'adam', 'ted', 'jeffrey', 'warren', 'lance', 'rocco', 'gilles', 'david',
        'lawrence', 'ty', 'shawn', 'steve', 'chuck', 'derek', 'louie', 'michael',
        'aaron', 'donny', 'aiden', 'buzz', 'chad', 'evan', 'jake', 'kyle', 'rick',
        'kurt', 'michael', 'ralph', 'hines', 'sugar', 'chris', 'mike', 'romeo',
        'william', 'rob', 'j.r.', 'metta', 'carson', 'chaz', 'jack', 'roshon',
        'donald', 'gavin', 'ingo', 'jacoby', 'd.l.', 'andy', 'sean', 'brant',
        'corbin', 'keyshawn', 'bill', 'jack', 'alfonso', 'randy', 'tommy', 'tavis',
        'michael', 'riker', 'noah', 'redfoo', 'chris', 'gary', 'carlos', 'victor',
        'alek', 'andy', 'nick', 'hayes', 'doug', 'von', 'antonio', 'wanya', 'nyle',
        'geraldo', 'jake', 'ryan', 'calvin', 'james', 'rick', 'babyface', 'vanilla',
        'mr.', 'bonner', 'rashad', 'chris', 'frankie', 'jordan', 'terrell', 'nick',
        'juan', 'john', 'milo', 'demarcus', 'bobby', 'joe', 'james', 'kel', 'ray',
        'lamar', 'sean', 'karamo', 'alan', 'charles', 'veron', 'johnny', 'nev',
        'aj', 'nelly', 'martin', 'brian', 'matt', 'mike', 'iman', 'cody', 'jimmie',
        'jason', 'joseph', 'trevor', 'daniel', 'wayne', 'sam', 'vinny', 'barry',
        'jason', 'adrian', 'matt', 'tyson', 'harry', 'mauricio', 'joey', 'dwight',
        'danny', 'stephen', 'eric', 'reginald', 'corey', 'baron', 'andy', 'robert',
        'scott', 'dylan'
    }
    
    # Known pro dancer genders (for cross-validation)
    male_pros = {
        'alec mazo', 'louis van amstel', 'maksim chmerkoskiy', 'tony dovolani',
        'jonathan roberts', 'nick kosovich', 'derek hough', 'mark ballas',
        'corky ballas', 'dmitry chaplin', 'tristan macmanus', 'valentin chmerkovskiy',
        'sasha farber', 'keo motsepe', 'artem chigvintsev', 'gleb savchenko',
        'alan bersten', 'brandon armstrong', 'pasha pashkov', 'ezra sosa',
        'val chmerkovskiy', 'jan ravnik', 'henry byalikov'
    }
    
    female_pros = {
        'charlotte jorgensen', 'edyta sliwinska', 'ashly delgrosso', 'cheryl burke',
        'anna trebunskaya', 'karina smirnoff', 'kym johnson', 'julianne hough',
        'lacey schwimmer', 'chelsie hightower', 'peta murgatroyd', 'sharna burgess',
        'lindsay arnold', 'witney carson', 'emma slater', 'allison holker',
        'jenna johnson', 'britt stewart', 'daniella karagach', 'kym herjavec',
        'koko iwasaki', 'rylee arnold'
    }
    
    genders = []
    
    for idx, row in df.iterrows():
        name = row['celebrity_name'].lower()
        first_name = name.split()[0] if name else ''
        partner = row['ballroom_partner'].lower() if pd.notna(row['ballroom_partner']) else ''
        
        # Method 1: Check first name
        if first_name in female_names:
            gender = 'Female'
        elif first_name in male_names:
            gender = 'Male'
        # Method 2: Cross-reference with partner gender
        elif partner in male_pros:
            gender = 'Female'  # If partner is male, celebrity is female
        elif partner in female_pros:
            gender = 'Male'    # If partner is female, celebrity is male
        else:
            # Default heuristic: check for common endings
            if first_name.endswith('a') or first_name.endswith('ie') or first_name.endswith('ey'):
                gender = 'Female'
            else:
                gender = 'Male'  # Default assumption
        
        genders.append(gender)
    
    df['gender'] = genders
    
    gender_counts = df['gender'].value_counts()
    print(f"Gender distribution:")
    print(f"  - Male: {gender_counts.get('Male', 0)}")
    print(f"  - Female: {gender_counts.get('Female', 0)}")
    
    return df


def aggregate_industry(df):
    """
    Aggregate celebrity industries into broader categories.
    """
    print("\n--- Aggregating Industry Categories ---")
    
    industry_mapping = {
        # Entertainment
        'Actor/Actress': 'Entertainment',
        'Singer/Rapper': 'Entertainment',
        'Musician': 'Entertainment',
        'Comedian': 'Entertainment',
        
        # Sports
        'Athlete': 'Sports',
        'Racing Driver': 'Sports',
        
        # Media/Influencer
        'TV Personality': 'Media/Influencer',
        'Social Media Personality': 'Media/Influencer',
        'Radio Personality': 'Media/Influencer',
        'News Anchor': 'Media/Influencer',
        'Sports Broadcaster': 'Media/Influencer',
        'Producer': 'Media/Influencer',
        'Journalist': 'Media/Influencer',
        
        # Fashion
        'Model': 'Fashion',
        'Beauty Pagent': 'Fashion',
        'Fashion Designer': 'Fashion',
        
        # Others
        'Politician': 'Others',
        'Entrepreneur': 'Others',
        'Astronaut': 'Others',
        'Magician': 'Others',
        'Motivational Speaker': 'Others',
        'Military': 'Others',
        'Fitness Instructor': 'Others',
        'Conservationist': 'Others',
        'Con artist': 'Others'
    }
    
    df['industry_category'] = df['celebrity_industry'].map(industry_mapping)
    df['industry_category'] = df['industry_category'].fillna('Others')
    
    print("Industry category distribution:")
    print(df['industry_category'].value_counts())
    
    return df


def group_regions(df):
    """
    Group celebrity home states/countries into larger regions.
    """
    print("\n--- Grouping Regions ---")
    
    # US State to Region mapping
    us_south = {'alabama', 'arkansas', 'florida', 'georgia', 'kentucky', 'louisiana',
                'mississippi', 'north carolina', 'south carolina', 'tennessee', 
                'texas', 'virginia', 'west virginia', 'delaware', 'maryland'}
    
    us_west = {'california', 'oregon', 'washington', 'nevada', 'arizona', 'utah',
               'colorado', 'new mexico', 'hawaii', 'alaska', 'idaho', 'montana',
               'wyoming'}
    
    us_midwest = {'ohio', 'michigan', 'indiana', 'illinois', 'wisconsin', 'minnesota',
                  'iowa', 'missouri', 'kansas', 'nebraska', 'north dakota', 'south dakota'}
    
    us_northeast = {'maine', 'new hampshire', 'vermont', 'massachusetts', 'rhode island',
                    'connecticut', 'new york', 'new jersey', 'pennsylvania'}
    
    def get_region(row):
        state = str(row['celebrity_homestate']).lower().strip() if pd.notna(row['celebrity_homestate']) else ''
        country = str(row['celebrity_homecountry/region']).lower().strip() if pd.notna(row['celebrity_homecountry/region']) else ''
        
        if country != 'united states' and country != '':
            return 'International'
        elif state in us_south:
            return 'US-South'
        elif state in us_west:
            return 'US-West'
        elif state in us_midwest:
            return 'US-Midwest'
        elif state in us_northeast:
            return 'US-Northeast'
        elif state == 'washington d.c.':
            return 'US-Northeast'
        else:
            return 'US-Other'
    
    df['region'] = df.apply(get_region, axis=1)
    
    print("Region distribution:")
    print(df['region'].value_counts())
    
    return df


# ============================================================================
# PHASE 2: FAN VOTE RECONSTRUCTION MODEL
# ============================================================================

def get_season_method(season):
    """
    Determine which voting method was used for a given season.
    """
    if season <= 2:
        return 'rank'
    elif season <= 27:
        return 'percentage'
    else:
        return 'rank_judges_save'


def calculate_rank_score(judge_scores, fan_votes):
    """
    Calculate combined score using the Rank Method.
    Returns combined ranks (lower is better).
    """
    n = len(judge_scores)
    
    # Rank judge scores (1 = highest score)
    judge_ranks = np.argsort(np.argsort(-np.array(judge_scores))) + 1
    
    # Rank fan votes (1 = highest votes)
    fan_ranks = np.argsort(np.argsort(-np.array(fan_votes))) + 1
    
    # Combined rank (lower is better)
    combined_ranks = judge_ranks + fan_ranks
    
    return combined_ranks


def calculate_percentage_score(judge_scores, fan_votes):
    """
    Calculate combined score using the Percentage Method.
    Returns combined percentages (higher is better).
    """
    judge_total = sum(judge_scores)
    fan_total = sum(fan_votes)
    
    if judge_total == 0 or fan_total == 0:
        return np.zeros(len(judge_scores))
    
    judge_pct = np.array(judge_scores) / judge_total
    fan_pct = np.array(fan_votes) / fan_total
    
    combined_pct = judge_pct + fan_pct
    
    return combined_pct


def monte_carlo_fan_vote_reconstruction(long_df, elimination_history, n_samples=10000):
    """
    Reconstruct fan votes using Monte Carlo sampling with constraints.
    
    For each elimination event, sample fan votes that would result in the 
    observed elimination outcome.
    """
    print("\n" + "=" * 60)
    print("PHASE 2: Fan Vote Reconstruction Model (Monte Carlo)")
    print("=" * 60)
    
    fan_vote_estimates = {}  # (season, week, contestant) -> {'mean': x, 'std': y, 'ci_low': a, 'ci_high': b}
    
    seasons = sorted(long_df['season'].unique())
    
    for season in seasons:
        method = get_season_method(season)
        season_data = long_df[long_df['season'] == season]
        
        if season not in elimination_history:
            continue
        
        for week, eliminated in elimination_history[season]:
            # Get contestants still in competition this week
            week_data = season_data[season_data['week'] == week]
            
            if len(week_data) < 2:
                continue
            
            contestants = week_data['contestant'].tolist()
            judge_scores = week_data['total_judge_score'].tolist()
            
            if eliminated not in contestants:
                continue
            
            eliminated_idx = contestants.index(eliminated)
            n_contestants = len(contestants)
            
            # Monte Carlo sampling
            valid_samples = []
            
            for _ in range(n_samples):
                # Sample fan votes from Dirichlet distribution
                # Use uniform alpha (could be refined with priors)
                alpha = np.ones(n_contestants)
                fan_votes = np.random.dirichlet(alpha) * 1000000  # Scale to millions
                
                # Calculate combined scores based on method
                if method == 'rank' or method == 'rank_judges_save':
                    combined = calculate_rank_score(judge_scores, fan_votes)
                    # For rank method, eliminated should have highest rank sum (worst)
                    if np.argmax(combined) == eliminated_idx:
                        valid_samples.append(fan_votes)
                else:  # percentage
                    combined = calculate_percentage_score(judge_scores, fan_votes)
                    # For percentage method, eliminated should have lowest percentage
                    if np.argmin(combined) == eliminated_idx:
                        valid_samples.append(fan_votes)
            
            # Calculate statistics from valid samples
            if len(valid_samples) > 10:
                valid_samples = np.array(valid_samples)
                
                for i, contestant in enumerate(contestants):
                    contestant_votes = valid_samples[:, i]
                    
                    mean_vote = np.mean(contestant_votes)
                    std_vote = np.std(contestant_votes)
                    ci_low = np.percentile(contestant_votes, 2.5)
                    ci_high = np.percentile(contestant_votes, 97.5)
                    
                    fan_vote_estimates[(season, week, contestant)] = {
                        'mean': mean_vote,
                        'std': std_vote,
                        'ci_low': ci_low,
                        'ci_high': ci_high,
                        'n_valid_samples': len(valid_samples),
                        'acceptance_rate': len(valid_samples) / n_samples
                    }
    
    print(f"\nFan vote estimates computed for {len(fan_vote_estimates)} contestant-week combinations")
    
    # Summary statistics
    acceptance_rates = [v['acceptance_rate'] for v in fan_vote_estimates.values()]
    if acceptance_rates:
        print(f"Average acceptance rate: {np.mean(acceptance_rates):.4f}")
        print(f"Acceptance rate range: [{min(acceptance_rates):.4f}, {max(acceptance_rates):.4f}]")
    
    return fan_vote_estimates


def compute_fan_support_summary(fan_vote_estimates, long_df):
    """
    Compute summary statistics of estimated fan support for each contestant.
    """
    print("\n--- Computing Fan Support Summary ---")
    
    contestant_support = defaultdict(list)
    
    for (season, week, contestant), stats in fan_vote_estimates.items():
        contestant_support[(season, contestant)].append({
            'week': week,
            'mean_vote': stats['mean'],
            'std_vote': stats['std'],
            'ci_low': stats['ci_low'],
            'ci_high': stats['ci_high']
        })
    
    # Create summary dataframe
    summary_records = []
    
    for (season, contestant), week_stats in contestant_support.items():
        avg_mean_vote = np.mean([w['mean_vote'] for w in week_stats])
        avg_std_vote = np.mean([w['std_vote'] for w in week_stats])
        weeks_competed = len(week_stats)
        
        summary_records.append({
            'season': season,
            'contestant': contestant,
            'avg_estimated_fan_vote': avg_mean_vote,
            'avg_uncertainty': avg_std_vote,
            'weeks_with_estimates': weeks_competed
        })
    
    summary_df = pd.DataFrame(summary_records)
    
    # Merge with original data to get placement
    contestant_placements = long_df.groupby(['season', 'contestant']).first().reset_index()[['season', 'contestant', 'placement']]
    summary_df = summary_df.merge(contestant_placements, on=['season', 'contestant'], how='left')
    
    print(f"Summary computed for {len(summary_df)} contestant-season combinations")
    
    return summary_df


# ============================================================================
# PHASE 3: METHOD COMPARISON (WHAT-IF SCENARIOS)
# ============================================================================

def compare_voting_methods(long_df, elimination_history, fan_vote_estimates):
    """
    Compare Rank vs Percentage methods across all seasons.
    Re-simulate eliminations using both methods.
    """
    print("\n" + "=" * 60)
    print("PHASE 3: Voting Method Comparison (What-If Scenarios)")
    print("=" * 60)
    
    comparison_results = []
    
    for season in sorted(long_df['season'].unique()):
        original_method = get_season_method(season)
        
        if season not in elimination_history:
            continue
        
        season_data = long_df[long_df['season'] == season]
        
        for week, actual_eliminated in elimination_history[season]:
            week_data = season_data[season_data['week'] == week]
            
            if len(week_data) < 2:
                continue
            
            contestants = week_data['contestant'].tolist()
            judge_scores = week_data['total_judge_score'].tolist()
            
            # Get estimated fan votes for this week
            fan_votes = []
            for c in contestants:
                key = (season, week, c)
                if key in fan_vote_estimates:
                    fan_votes.append(fan_vote_estimates[key]['mean'])
                else:
                    # Use uniform vote if no estimate available
                    fan_votes.append(1000000 / len(contestants))
            
            # Simulate with Rank method
            rank_combined = calculate_rank_score(judge_scores, fan_votes)
            rank_eliminated_idx = np.argmax(rank_combined)
            rank_eliminated = contestants[rank_eliminated_idx]
            
            # Simulate with Percentage method  
            pct_combined = calculate_percentage_score(judge_scores, fan_votes)
            pct_eliminated_idx = np.argmin(pct_combined)
            pct_eliminated = contestants[pct_eliminated_idx]
            
            comparison_results.append({
                'season': season,
                'week': week,
                'original_method': original_method,
                'actual_eliminated': actual_eliminated,
                'rank_method_eliminated': rank_eliminated,
                'percentage_method_eliminated': pct_eliminated,
                'rank_matches_actual': rank_eliminated == actual_eliminated,
                'pct_matches_actual': pct_eliminated == actual_eliminated,
                'methods_agree': rank_eliminated == pct_eliminated,
                'would_change_outcome': rank_eliminated != pct_eliminated
            })
    
    comparison_df = pd.DataFrame(comparison_results)
    
    # Summary statistics
    print(f"\nTotal elimination events analyzed: {len(comparison_df)}")
    
    n_methods_agree = comparison_df['methods_agree'].sum()
    n_would_change = comparison_df['would_change_outcome'].sum()
    
    print(f"Events where methods agree: {n_methods_agree} ({n_methods_agree/len(comparison_df)*100:.1f}%)")
    print(f"Events where methods differ: {n_would_change} ({n_would_change/len(comparison_df)*100:.1f}%)")
    
    # Analysis by original method type
    for method in ['rank', 'percentage', 'rank_judges_save']:
        method_df = comparison_df[comparison_df['original_method'] == method]
        if len(method_df) > 0:
            match_rate = method_df['methods_agree'].mean() * 100
            print(f"\n{method.upper()} seasons:")
            print(f"  - Total events: {len(method_df)}")
            print(f"  - Method agreement rate: {match_rate:.1f}%")
    
    return comparison_df


def analyze_controversy_cases(df, long_df, fan_vote_estimates, comparison_df):
    """
    Deep analysis of the four controversy cases mentioned in the problem.
    """
    print("\n" + "=" * 60)
    print("PHASE 3.3: Controversy Case Analysis")
    print("=" * 60)
    
    controversy_cases = [
        {'name': 'Jerry Rice', 'season': 2, 'issue': '5 weeks lowest judge scores, runner up'},
        {'name': 'Billy Ray Cyrus', 'season': 4, 'issue': '6 weeks lowest judge scores, 5th place'},
        {'name': 'Bristol Palin', 'season': 11, 'issue': '12 times lowest judge scores, 3rd place'},
        {'name': 'Bobby Bones', 'season': 27, 'issue': 'Consistently low scores, won'}
    ]
    
    case_analyses = []
    
    for case in controversy_cases:
        name = case['name']
        season = case['season']
        
        print(f"\n--- {name} (Season {season}) ---")
        print(f"Issue: {case['issue']}")
        
        # Get contestant data
        contestant_data = df[(df['celebrity_name'] == name) & (df['season'] == season)]
        long_data = long_df[(long_df['contestant'] == name) & (long_df['season'] == season)]
        
        if len(contestant_data) == 0:
            print(f"  Warning: No data found for {name}")
            continue
        
        row = contestant_data.iloc[0]
        placement = row['placement']
        
        print(f"Final Placement: {placement}")
        
        # Calculate how many weeks they had lowest judge scores
        season_long = long_df[long_df['season'] == season]
        weeks_lowest = 0
        total_weeks = 0
        
        for week in long_data['week'].unique():
            week_scores = season_long[season_long['week'] == week]
            if len(week_scores) > 1:
                total_weeks += 1
                contestant_score = long_data[long_data['week'] == week]['total_judge_score'].values[0]
                min_score = week_scores['total_judge_score'].min()
                if contestant_score == min_score:
                    weeks_lowest += 1
        
        print(f"Weeks with lowest judge score: {weeks_lowest}/{total_weeks}")
        
        # Get estimated fan support
        contestant_votes = []
        for week in long_data['week'].unique():
            key = (season, week, name)
            if key in fan_vote_estimates:
                contestant_votes.append(fan_vote_estimates[key]['mean'])
        
        if contestant_votes:
            avg_fan_support = np.mean(contestant_votes)
            print(f"Estimated avg fan support: {avg_fan_support:,.0f}")
        
        # Check method comparison for their season
        season_comparison = comparison_df[comparison_df['season'] == season]
        method_changes = season_comparison[season_comparison['would_change_outcome']].shape[0]
        print(f"Method changes outcome in season: {method_changes} events")
        
        # What if different method was used?
        original_method = get_season_method(season)
        print(f"Original method: {original_method}")
        
        case_analyses.append({
            'name': name,
            'season': season,
            'placement': placement,
            'weeks_lowest_score': weeks_lowest,
            'total_weeks': total_weeks,
            'avg_estimated_fan_support': np.mean(contestant_votes) if contestant_votes else None,
            'original_method': original_method,
            'method_change_events': method_changes
        })
    
    return pd.DataFrame(case_analyses)


# ============================================================================
# PHASE 4: FACTOR ANALYSIS
# ============================================================================

def analyze_factors(df, fan_support_summary):
    """
    Analyze how different factors impact fan support and outcomes.
    """
    print("\n" + "=" * 60)
    print("PHASE 4: Factor Analysis")
    print("=" * 60)
    
    # Merge demographic data with fan support estimates
    analysis_df = fan_support_summary.merge(
        df[['celebrity_name', 'season', 'celebrity_age_during_season', 
            'gender', 'industry_category', 'region', 'ballroom_partner']].drop_duplicates(),
        left_on=['contestant', 'season'],
        right_on=['celebrity_name', 'season'],
        how='left'
    )
    
    print("\n--- Factor Impact Analysis ---")
    
    # 1. Gender analysis
    print("\n1. Gender Impact:")
    gender_stats = analysis_df.groupby('gender').agg({
        'avg_estimated_fan_vote': ['mean', 'std', 'count'],
        'placement': 'mean'
    }).round(2)
    print(gender_stats)
    
    # 2. Industry analysis
    print("\n2. Industry Impact:")
    industry_stats = analysis_df.groupby('industry_category').agg({
        'avg_estimated_fan_vote': ['mean', 'std', 'count'],
        'placement': 'mean'
    }).round(2)
    print(industry_stats)
    
    # 3. Region analysis
    print("\n3. Region Impact:")
    region_stats = analysis_df.groupby('region').agg({
        'avg_estimated_fan_vote': ['mean', 'std', 'count'],
        'placement': 'mean'
    }).round(2)
    print(region_stats)
    
    # 4. Age analysis (binned)
    analysis_df['age_group'] = pd.cut(
        analysis_df['celebrity_age_during_season'],
        bins=[0, 25, 35, 45, 55, 100],
        labels=['<25', '25-35', '35-45', '45-55', '55+']
    )
    
    print("\n4. Age Group Impact:")
    age_stats = analysis_df.groupby('age_group').agg({
        'avg_estimated_fan_vote': ['mean', 'std', 'count'],
        'placement': 'mean'
    }).round(2)
    print(age_stats)
    
    return analysis_df


def calculate_pro_dancer_elo(df, long_df):
    """
    Calculate ELO ratings for professional dancers based on their celebrities' performance.
    """
    print("\n--- Professional Dancer ELO Rating System ---")
    
    # Initialize ELO ratings
    initial_elo = 1500
    k_factor = 32  # Standard chess K-factor
    
    pro_elo = defaultdict(lambda: initial_elo)
    pro_history = defaultdict(list)
    
    # Process seasons in order
    for season in sorted(df['season'].unique()):
        season_df = df[df['season'] == season]
        n_contestants = len(season_df)
        
        for idx, row in season_df.iterrows():
            pro = row['ballroom_partner']
            placement = row['placement']
            
            if pd.isna(pro) or pd.isna(placement):
                continue
            
            # Expected placement based on average performance
            expected_placement = (n_contestants + 1) / 2  # Middle placement
            
            # Score: better (lower) placement = higher score
            # Normalize to 0-1 scale
            actual_score = 1 - (placement - 1) / (n_contestants - 1) if n_contestants > 1 else 0.5
            expected_score = 1 - (expected_placement - 1) / (n_contestants - 1) if n_contestants > 1 else 0.5
            
            # Update ELO
            elo_change = k_factor * (actual_score - expected_score)
            pro_elo[pro] += elo_change
            
            pro_history[pro].append({
                'season': season,
                'celebrity': row['celebrity_name'],
                'placement': placement,
                'n_contestants': n_contestants,
                'elo_after': pro_elo[pro]
            })
    
    # Create summary dataframe
    elo_records = []
    for pro, history in pro_history.items():
        seasons_competed = len(history)
        best_placement = min(h['placement'] for h in history)
        wins = sum(1 for h in history if h['placement'] == 1)
        top3 = sum(1 for h in history if h['placement'] <= 3)
        
        elo_records.append({
            'pro_dancer': pro,
            'final_elo': pro_elo[pro],
            'seasons_competed': seasons_competed,
            'best_placement': best_placement,
            'wins': wins,
            'top_3_finishes': top3,
            'win_rate': wins / seasons_competed if seasons_competed > 0 else 0
        })
    
    elo_df = pd.DataFrame(elo_records).sort_values('final_elo', ascending=False)
    
    print("\nTop 10 Pro Dancers by ELO:")
    print(elo_df.head(10).to_string(index=False))
    
    print("\nBottom 5 Pro Dancers by ELO (min 3 seasons):")
    bottom_df = elo_df[elo_df['seasons_competed'] >= 3].tail(5)
    print(bottom_df.to_string(index=False))
    
    return elo_df, pro_history


# ============================================================================
# PHASE 5: ADVANCED INNOVATION ANALYSIS
# ============================================================================

def calculate_fan_stickiness(long_df, fan_vote_estimates):
    """
    Calculate fan stickiness/loyalty index.
    High stickiness = survives despite score drops.
    """
    print("\n" + "=" * 60)
    print("PHASE 5: Advanced Innovation Analysis")
    print("=" * 60)
    print("\n--- Fan Stickiness/Loyalty Index ---")
    
    stickiness_records = []
    
    for season in long_df['season'].unique():
        season_data = long_df[long_df['season'] == season]
        
        for contestant in season_data['contestant'].unique():
            contestant_data = season_data[season_data['contestant'] == contestant].sort_values('week')
            
            if len(contestant_data) < 2:
                continue
            
            # Calculate score changes and survival
            weeks = contestant_data['week'].tolist()
            scores = contestant_data['avg_judge_score'].tolist()
            
            score_drops = 0
            survived_drops = 0
            
            for i in range(1, len(scores)):
                if scores[i] < scores[i-1]:
                    score_drops += 1
                    survived_drops += 1  # They survived since we have next week data
            
            # Stickiness = survived_drops / max(score_drops, 1)
            # Also consider overall survival weeks vs judge rank
            max_week = max(weeks)
            avg_score = np.mean(scores)
            
            # Get season average for comparison
            season_avg = season_data.groupby('week')['avg_judge_score'].mean().mean()
            score_vs_average = avg_score - season_avg
            
            stickiness = survived_drops / max(score_drops, 1) if score_drops > 0 else 1.0
            
            stickiness_records.append({
                'season': season,
                'contestant': contestant,
                'weeks_competed': len(weeks),
                'avg_score': avg_score,
                'score_vs_season_avg': score_vs_average,
                'score_drops': score_drops,
                'survived_drops': survived_drops,
                'stickiness_index': stickiness,
                'placement': contestant_data['placement'].iloc[0]
            })
    
    stickiness_df = pd.DataFrame(stickiness_records)
    
    # Identify high stickiness contestants (survived despite below-average scores)
    high_stickiness = stickiness_df[
        (stickiness_df['score_vs_season_avg'] < 0) & 
        (stickiness_df['placement'] <= 5)
    ].sort_values('stickiness_index', ascending=False)
    
    print("\nHigh Stickiness Contestants (below avg scores but top 5 placement):")
    print(high_stickiness.head(10).to_string(index=False))
    
    return stickiness_df


def calculate_momentum_effect(long_df):
    """
    Calculate the momentum effect (score improvement impact).
    """
    print("\n--- Momentum/Growth Narrative Analysis ---")
    
    momentum_records = []
    
    for season in long_df['season'].unique():
        season_data = long_df[long_df['season'] == season]
        
        for contestant in season_data['contestant'].unique():
            contestant_data = season_data[season_data['contestant'] == contestant].sort_values('week')
            
            if len(contestant_data) < 3:
                continue
            
            scores = contestant_data['avg_judge_score'].tolist()
            
            # Calculate momentum metrics
            improvements = 0
            declines = 0
            total_improvement = 0
            
            for i in range(1, len(scores)):
                diff = scores[i] - scores[i-1]
                if diff > 0:
                    improvements += 1
                    total_improvement += diff
                elif diff < 0:
                    declines += 1
            
            # Trend: linear regression slope
            weeks = list(range(len(scores)))
            if len(weeks) > 1:
                slope = np.polyfit(weeks, scores, 1)[0]
            else:
                slope = 0
            
            momentum_records.append({
                'season': season,
                'contestant': contestant,
                'weeks_competed': len(scores),
                'improvement_weeks': improvements,
                'decline_weeks': declines,
                'total_improvement': total_improvement,
                'score_trend_slope': slope,
                'first_week_score': scores[0],
                'last_week_score': scores[-1],
                'placement': contestant_data['placement'].iloc[0]
            })
    
    momentum_df = pd.DataFrame(momentum_records)
    
    # Analyze correlation between momentum and placement
    correlation = momentum_df['score_trend_slope'].corr(momentum_df['placement'])
    print(f"\nCorrelation between score trend and placement: {correlation:.3f}")
    print("(Negative correlation means improvement helps)")
    
    # Best improvers
    best_improvers = momentum_df.nlargest(10, 'score_trend_slope')
    print("\nTop 10 Improvers (highest positive trend):")
    print(best_improvers[['contestant', 'season', 'score_trend_slope', 'placement']].to_string(index=False))
    
    return momentum_df


# ============================================================================
# PHASE 6: FAIRNESS & POLICY RECOMMENDATIONS
# ============================================================================

def calculate_fairness_metrics(long_df, fan_support_summary):
    """
    Calculate fairness metrics for the current system.
    """
    print("\n" + "=" * 60)
    print("PHASE 6: Fairness Metrics & Policy Recommendations")
    print("=" * 60)
    
    # Calculate average technical score vs final placement correlation
    contestant_scores = long_df.groupby(['season', 'contestant']).agg({
        'avg_judge_score': 'mean',
        'placement': 'first'
    }).reset_index()
    
    overall_correlation = contestant_scores['avg_judge_score'].corr(-contestant_scores['placement'])
    print(f"\nOverall Fairness (Judge Score vs Placement correlation): {overall_correlation:.3f}")
    print("(Higher = more aligned with technical skill)")
    
    # Calculate by method type
    fairness_by_method = []
    
    for season in long_df['season'].unique():
        method = get_season_method(season)
        season_scores = contestant_scores[contestant_scores['season'] == season]
        
        if len(season_scores) > 3:
            corr = season_scores['avg_judge_score'].corr(-season_scores['placement'])
            fairness_by_method.append({
                'season': season,
                'method': method,
                'fairness_correlation': corr,
                'n_contestants': len(season_scores)
            })
    
    fairness_df = pd.DataFrame(fairness_by_method)
    
    print("\nFairness by Voting Method:")
    method_fairness = fairness_df.groupby('method').agg({
        'fairness_correlation': ['mean', 'std'],
        'season': 'count'
    }).round(3)
    print(method_fairness)
    
    return fairness_df


def propose_new_scoring_system():
    """
    Propose and evaluate a new fairer scoring system.
    """
    print("\n--- Proposed New Scoring Systems ---")
    
    print("""
    PROPOSAL 1: Dynamic Weight System
    ==================================
    Score_w = α_w × Judge_% + (1-α_w) × Fan_%
    
    Where α_w increases over time:
    - Week 1-3: α = 0.4 (60% fan influence, build engagement)
    - Week 4-6: α = 0.5 (balanced)
    - Week 7+:  α = 0.6 (favor technical skill in finals)
    
    Rationale: Early weeks favor fan engagement for viewership,
    later weeks reward demonstrated skill improvement.
    
    PROPOSAL 2: Bottom-3 Judges' Save
    ==================================
    - Identify bottom 3 (not bottom 2) by combined scores
    - Judges vote to eliminate one of the three
    - Gives more protection to skilled dancers who might have
      temporary low fan support
    
    PROPOSAL 3: Handicap Percentage Method
    =======================================
    Adjusted_Fan_% = Fan_% × (1 + 0.1 × (Avg_Judge_Score - Season_Avg))
    
    Fans votes are amplified for technically skilled dancers,
    creating incentive for quality performance.
    
    PROPOSAL 4: Progressive Elimination Threshold
    ==============================================
    - Early weeks: Must be below 40th percentile combined to be at risk
    - Mid-season: Must be below 30th percentile
    - Late season: Must be below 25th percentile
    
    Creates "warming up" period for contestants.
    """)
    
    return {
        'dynamic_weight': {
            'early_alpha': 0.4,
            'mid_alpha': 0.5,
            'late_alpha': 0.6
        },
        'bottom_n': 3,
        'handicap_factor': 0.1
    }


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function that runs all phases of the analysis.
    """
    print("=" * 70)
    print("DANCING WITH THE STARS - MCM 2026 PROBLEM C ANALYSIS")
    print("=" * 70)
    
    # Phase 1: Data Loading and Cleaning
    filepath = '2026_MCM_Problem_C_Data.csv'
    df, judge_cols = load_and_clean_data(filepath)
    
    # Convert to long format
    long_df = convert_to_long_format(df, judge_cols)
    
    # Extract elimination history
    elimination_history = extract_elimination_history(df, judge_cols)
    
    # Feature Engineering
    df = infer_gender(df)
    df = aggregate_industry(df)
    df = group_regions(df)
    
    # Phase 2: Fan Vote Reconstruction
    fan_vote_estimates = monte_carlo_fan_vote_reconstruction(
        long_df, elimination_history, n_samples=5000
    )
    
    # Compute fan support summary
    fan_support_summary = compute_fan_support_summary(fan_vote_estimates, long_df)
    
    # Phase 3: Method Comparison
    comparison_df = compare_voting_methods(long_df, elimination_history, fan_vote_estimates)
    
    # Controversy Case Analysis
    case_analysis = analyze_controversy_cases(df, long_df, fan_vote_estimates, comparison_df)
    
    # Phase 4: Factor Analysis
    factor_analysis_df = analyze_factors(df, fan_support_summary)
    
    # Pro Dancer ELO
    elo_df, pro_history = calculate_pro_dancer_elo(df, long_df)
    
    # Phase 5: Advanced Innovation
    stickiness_df = calculate_fan_stickiness(long_df, fan_vote_estimates)
    momentum_df = calculate_momentum_effect(long_df)
    
    # Phase 6: Fairness & Recommendations
    fairness_df = calculate_fairness_metrics(long_df, fan_support_summary)
    new_system = propose_new_scoring_system()
    
    # Save results
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)
    
    # Save processed data
    df.to_csv('processed_data.csv', index=False)
    long_df.to_csv('long_format_data.csv', index=False)
    fan_support_summary.to_csv('fan_support_estimates.csv', index=False)
    comparison_df.to_csv('method_comparison.csv', index=False)
    elo_df.to_csv('pro_dancer_elo.csv', index=False)
    stickiness_df.to_csv('fan_stickiness.csv', index=False)
    momentum_df.to_csv('momentum_analysis.csv', index=False)
    fairness_df.to_csv('fairness_metrics.csv', index=False)
    
    print("\nAll results saved to CSV files.")
    
    # Final Summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE - KEY FINDINGS SUMMARY")
    print("=" * 70)
    
    print(f"""
    1. DATA OVERVIEW:
       - {len(df)} contestants across {df['season'].nunique()} seasons
       - Gender distribution: {df['gender'].value_counts().to_dict()}
    
    2. FAN VOTE RECONSTRUCTION:
       - Estimated fan votes for {len(fan_vote_estimates)} contestant-week combinations
       - Monte Carlo acceptance rate indicates model constraint satisfaction
    
    3. METHOD COMPARISON:
       - {comparison_df['methods_agree'].sum()}/{len(comparison_df)} events: methods agree
       - {comparison_df['would_change_outcome'].sum()} events would have different outcome
    
    4. PRO DANCER IMPACT:
       - Top ELO dancer: {elo_df.iloc[0]['pro_dancer']} ({elo_df.iloc[0]['final_elo']:.0f})
       - Highest win rate: {elo_df.nlargest(1, 'win_rate').iloc[0]['pro_dancer']}
    
    5. FAIRNESS ANALYSIS:
       - Judge Score-Placement correlation varies by method
       - Proposed improvements: Dynamic weights, Bottom-3 save, Handicap system
    """)
    
    return {
        'df': df,
        'long_df': long_df,
        'fan_vote_estimates': fan_vote_estimates,
        'fan_support_summary': fan_support_summary,
        'comparison_df': comparison_df,
        'case_analysis': case_analysis,
        'elo_df': elo_df,
        'stickiness_df': stickiness_df,
        'momentum_df': momentum_df,
        'fairness_df': fairness_df
    }


if __name__ == '__main__':
    results = main()
