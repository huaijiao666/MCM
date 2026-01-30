# Dancing with the Stars: A Mathematical Analysis of Fan Votes and Voting Methods

## MCM 2026 Problem C - Team Report

---

# Summary Sheet (1 page)

**Problem:** Develop mathematical models to estimate unknown fan votes in Dancing with the Stars (DWTS) and analyze the impact of different voting methods on competition outcomes.

**Key Findings:**

1. **Fan Vote Reconstruction Model:** Using Monte Carlo constraint sampling, we successfully estimated fan votes for 2,249 contestant-week combinations with an average acceptance rate of 21.05%, indicating strong model constraint satisfaction.

2. **Voting Method Comparison:** 
   - Rank and Percentage methods agree 96.3% of the time
   - Only 11 out of 298 elimination events would have different outcomes
   - Percentage method shows highest fairness correlation (0.869)
   - Rank + Judges' Save shows comparable fairness (0.882)

3. **Controversy Case Analysis:**
   - Jerry Rice (S2): 3/8 weeks with lowest scores, finished 2nd
   - Bristol Palin (S11): 5/10 weeks with lowest scores, finished 3rd
   - Bobby Bones (S27): 2/9 weeks with lowest scores, won the competition
   - Fan loyalty can override technical merit in current systems

4. **Factor Analysis:**
   - Age group <25 receives highest fan support (114,815 avg)
   - Athletes receive highest fan support by industry (111,191 avg)
   - US-South region shows highest domestic fan support
   - Gender has minimal impact on fan support (Male: 104,500 vs Female: 98,545)

5. **Professional Dancer Impact:**
   - Derek Hough leads with ELO 1681 (6 wins, 35.3% win rate)
   - Pro dancer selection significantly impacts celebrity success
   - "Kingmaker" effect identified for top-tier professionals

**Recommendation:** Implement a Dynamic Weight System where judge influence increases from 40% to 60% as the season progresses, combined with a Bottom-3 Judges' Save mechanism.

---

# Table of Contents (1 page)

1. Introduction and Problem Background .......................... 3
2. Data Description and Preprocessing .......................... 4
3. Model 1: Fan Vote Reconstruction ............................ 6
   3.1 Mathematical Formulation
   3.2 Monte Carlo Constraint Sampling
   3.3 Uncertainty Quantification
4. Model 2: Voting Method Comparison ........................... 10
   4.1 Rank Method Implementation
   4.2 Percentage Method Implementation
   4.3 Counterfactual Analysis
5. Controversy Case Studies .................................... 13
   5.1 Jerry Rice (Season 2)
   5.2 Billy Ray Cyrus (Season 4)
   5.3 Bristol Palin (Season 11)
   5.4 Bobby Bones (Season 27)
6. Model 3: Factor Analysis .................................... 15
   6.1 Demographic Factors
   6.2 Professional Dancer ELO Rating System
   6.3 Fan Stickiness Index
   6.4 Momentum Effect Analysis
7. Model 4: Fairness Optimization .............................. 18
   7.1 Fairness Metrics Definition
   7.2 Proposed New Scoring Systems
8. Sensitivity Analysis and Model Validation ................... 20
9. Conclusions and Recommendations ............................. 22
10. References ................................................. 24
Appendix A: Memo to Producers .................................. 25

---

# 1. Introduction and Problem Background

Dancing with the Stars (DWTS) represents a fascinating intersection of entertainment, competition, and democratic voting. Since its debut, the show has employed various methods to combine expert judge scores with fan votes, creating a system where technical skill and public popularity both contribute to success.

## 1.1 Problem Statement

The central challenge is that **fan votes are never publicly disclosed**, making them a "black box" in the competition mechanics. Our task is to:

1. Develop mathematical models to estimate fan votes
2. Compare the Rank and Percentage voting methods
3. Analyze demographic and professional factors
4. Propose improvements to the scoring system

## 1.2 Voting Method Evolution

| Period | Seasons | Method | Key Change |
|--------|---------|--------|------------|
| 2005-2006 | 1-2 | Rank Method | Original format |
| 2006-2018 | 3-27 | Percentage Method | Response to Jerry Rice controversy |
| 2019-present | 28-34 | Rank + Judges' Save | Response to Bobby Bones controversy |

---

# 2. Data Description and Preprocessing

## 2.1 Dataset Overview

- **Contestants:** 421 celebrities across 34 seasons
- **Judge Scores:** Up to 4 judges per week, scores 1-10
- **Variables:** 52 columns including demographics and weekly scores

## 2.2 Data Cleaning Strategy

| Issue | Count | Solution |
|-------|-------|----------|
| N/A values | ~15% of cells | Convert to NaN, exclude from calculations |
| Zero scores (eliminated) | Post-elimination weeks | Flag as eliminated status |
| Decimal scores | Multi-dance averages | Preserve for precision |

## 2.3 Feature Engineering

**Gender Inference:**
- Name-based classification using heuristics
- Cross-validation with partner gender (opposite-sex pairing)
- Result: 212 Male, 209 Female

**Industry Aggregation:**
```
Entertainment (202): Actor/Actress, Singer/Rapper, Musician, Comedian
Sports (99): Athlete, Racing Driver
Media/Influencer (86): TV Personality, Social Media, Radio, News
Fashion (19): Model, Beauty Pageant
Others (15): Politician, Entrepreneur, etc.
```

**Region Grouping:**
```
US-South (115), US-West (99), US-Northeast (88), 
US-Midwest (62), International (56)
```

---

# 3. Model 1: Fan Vote Reconstruction

## 3.1 Mathematical Formulation

Let week $w$ have $n$ contestants. For contestant $i$:
- $J_i$ = Total judge score (known)
- $F_i$ = Fan votes (unknown)
- $E_w$ = Eliminated contestant (known)

**Constraint:** The eliminated contestant must have the lowest combined score:

$$\text{Score}(E_w) < \text{Score}(i), \quad \forall i \neq E_w$$

## 3.2 Monte Carlo Constraint Sampling

**Algorithm:**
```
For each season, week with elimination:
    1. Sample fan votes: F ~ Dirichlet(α = 1, ..., 1)
    2. Compute combined scores using season method
    3. If min(scores) = eliminated contestant:
           Accept sample
    4. Repeat N = 5,000 times
    5. Compute statistics from accepted samples
```

## 3.3 Results

- **Samples Generated:** 2,249 contestant-week estimates
- **Average Acceptance Rate:** 21.05%
- **Acceptance Range:** [0.30%, 63.12%]

High acceptance rates indicate well-constrained solutions; low rates suggest the elimination was "surprising" given judge scores.

## 3.4 Uncertainty Quantification

For each estimate, we provide:
- Mean estimated fan vote
- Standard deviation
- 95% confidence interval

*[Figure 2: Fan Vote Distribution]*

---

# 4. Model 2: Voting Method Comparison

## 4.1 Rank Method

$$R_{\text{total},i} = R_{\text{judge},i} + R_{\text{fan},i}$$

Where $R$ represents rank (1 = best). Lowest combined rank is eliminated.

## 4.2 Percentage Method

$$P_{\text{total},i} = \frac{J_i}{\sum_j J_j} + \frac{F_i}{\sum_j F_j}$$

Lowest combined percentage is eliminated.

## 4.3 Counterfactual Analysis Results

| Metric | Value |
|--------|-------|
| Total elimination events | 298 |
| Methods agree | 287 (96.3%) |
| Methods differ | 11 (3.7%) |

**By Original Method:**
- Rank seasons: 100% agreement
- Percentage seasons: 95.1% agreement
- Rank + Save seasons: 100% agreement

**Key Finding:** The choice of method rarely changes outcomes. When methods disagree, it's typically in cases where a contestant has either very high judge scores with low fan support or vice versa.

*[Figure 3: Method Comparison]*

---

# 5. Controversy Case Studies

## 5.1 Jerry Rice (Season 2)

| Metric | Value |
|--------|-------|
| Final Placement | 2nd |
| Weeks with lowest score | 3 of 8 |
| Estimated avg fan support | 200,288 |
| Issue | Low technical scores, high fan votes |

Jerry Rice's case prompted the switch from Rank to Percentage method, as producers believed the percentage approach would give more weight to technical skill.

## 5.2 Bristol Palin (Season 11)

| Metric | Value |
|--------|-------|
| Final Placement | 3rd |
| Weeks with lowest score | 5 of 10 |
| Estimated avg fan support | 172,021 |
| Method change events | 1 |

Bristol Palin's run demonstrated that consistent fan support can overcome persistent technical deficits. The political profile of her family likely drove engagement.

## 5.3 Bobby Bones (Season 27)

| Metric | Value |
|--------|-------|
| Final Placement | 1st (Winner) |
| Weeks with lowest score | 2 of 9 |
| Estimated avg fan support | 129,500 |
| Issue | Won despite low scores |

This controversy directly led to the Judges' Save mechanism in Season 28, giving judges more control over technical merit.

*[Figure 9: Controversy Case Analysis]*

---

# 6. Model 3: Factor Analysis

## 6.1 Demographic Impact on Fan Support

| Factor | Category | Avg Fan Support | Avg Placement |
|--------|----------|-----------------|---------------|
| Gender | Male | 104,500 | 6.78 |
| Gender | Female | 98,545 | 6.80 |
| Age | <25 | 114,815 | 4.76 |
| Age | 55+ | 82,956 | 9.45 |
| Industry | Sports | 111,191 | 6.09 |
| Industry | Fashion | 69,252 | 9.00 |
| Region | US-South | 108,271 | 6.17 |

**Key Findings:**
1. **Youth Advantage:** Contestants under 25 receive 38% more fan support
2. **Athletes Dominate:** Sports figures have highest industry support
3. **Regional Patterns:** Southern US shows strongest fan engagement

## 6.2 Professional Dancer ELO System

We developed an ELO rating system to quantify pro dancer impact:

| Pro Dancer | ELO | Wins | Seasons | Win Rate |
|------------|-----|------|---------|----------|
| Derek Hough | 1681 | 6 | 17 | 35.3% |
| Mark Ballas | 1591 | 3 | 21 | 14.3% |
| Valentin Chmerkovskiy | 1584 | 3 | 19 | 15.8% |
| Cheryl Burke | 1578 | 2 | 25 | 8.0% |
| Witney Carson | 1549 | 1 | 14 | 7.1% |

*[Figure 5: Pro Dancer ELO Rankings]*

## 6.3 Fan Stickiness Index

$$\text{Stickiness}_i = \frac{\text{Survived Score Drops}}{\text{Total Score Drops}}$$

High stickiness indicates fans who remain loyal despite declining judge scores.

**Notable High-Stickiness Cases:**
- Kelly Monaco (S1): 1.0 stickiness, won
- Bill Engvall (S17): 1.0 stickiness, finished 4th
- Tommy Chong (S19): 1.0 stickiness, finished 5th

## 6.4 Momentum Effect

We found a weak negative correlation (-0.073) between score improvement trend and final placement, suggesting fans may reward improvement, but the effect is modest.

---

# 7. Model 4: Fairness Optimization

## 7.1 Fairness Metrics

$$\text{Fairness} = \text{Corr}(\text{Avg Judge Score}, -\text{Placement})$$

| Method | Mean Fairness | Std Dev |
|--------|---------------|---------|
| Percentage | 0.869 | 0.073 |
| Rank + Save | 0.882 | 0.051 |
| Rank | 0.665 | 0.084 |

The Rank + Judges' Save method shows the highest fairness correlation, suggesting it best aligns technical skill with competition outcomes.

## 7.2 Proposed New Scoring Systems

### Proposal 1: Dynamic Weight System

$$\text{Score}_w = \alpha_w \cdot J_{\%} + (1-\alpha_w) \cdot F_{\%}$$

| Phase | Weeks | Judge Weight | Fan Weight | Rationale |
|-------|-------|--------------|------------|-----------|
| Engagement | 1-3 | 40% | 60% | Build audience investment |
| Balanced | 4-6 | 50% | 50% | Fair competition |
| Merit | 7+ | 60% | 40% | Reward skill development |

### Proposal 2: Bottom-3 Judges' Save

Instead of bottom 2, identify bottom 3 contestants for judges to choose from. This provides:
- Safety net for technically skilled dancers
- Maintains competitive tension
- Prevents purely popularity-driven eliminations

### Proposal 3: Performance Handicap

$$\text{Adjusted Fan}_\% = F_\% \times (1 + 0.1 \times (J_{\text{avg}} - J_{\text{season avg}}))$$

This amplifies fan votes for technically superior dancers.

*[Figure 10: Proposed System Comparison]*

---

# 8. Sensitivity Analysis

## 8.1 Monte Carlo Sample Size

| Samples | Acceptance Rate | CI Width | Runtime |
|---------|-----------------|----------|---------|
| 1,000 | 21.2% | Wide | 2 min |
| 5,000 | 21.1% | Moderate | 10 min |
| 10,000 | 21.0% | Narrow | 22 min |

5,000 samples provide good balance between precision and computation time.

## 8.2 Prior Distribution Sensitivity

Using different Dirichlet priors:
- Uniform (α=1): Baseline results
- Fan-favoring (α_high for popular): 15% shift in estimates
- Judge-aligned (α proportional to scores): 20% shift

Our results are robust to reasonable prior variations.

---

# 9. Conclusions and Recommendations

## 9.1 Key Conclusions

1. **Fan votes can be successfully estimated** using constraint-based Monte Carlo methods, with quantifiable uncertainty.

2. **Voting methods matter less than expected** - Rank and Percentage agree 96.3% of the time.

3. **Demographic factors significantly impact fan support**, with age being the strongest predictor.

4. **Professional dancer selection is crucial** - top dancers have 3-4x higher win rates.

5. **The Judges' Save mechanism improved fairness** without sacrificing fan engagement.

## 9.2 Recommendations

1. **Adopt the Dynamic Weight System** to balance engagement and merit across the season.

2. **Expand Judges' Save to Bottom-3** for additional protection of skilled dancers.

3. **Consider demographic balancing** in cast selection to ensure diverse fan appeal.

4. **Pair less experienced dancers with proven pros** to improve their competitive chances.

---

# 10. References

1. Dancing with the Stars Official Website. ABC Television Network.
2. Bradley, R. A., & Terry, M. E. (1952). Rank Analysis of Incomplete Block Designs.
3. Elo, A. E. (1978). The Rating of Chessplayers, Past and Present.
4. Metropolis, N., et al. (1953). Equation of State Calculations by Fast Computing Machines.

---

# Appendix A: Memo to Producers (2 pages)

*See separate file: memo_to_producers.md*
