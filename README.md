# DWTS Analysis - MCM 2026 Problem C Solution

## Dancing with the Stars: A Mathematical Analysis of Fan Votes and Voting Methods

This repository contains a complete solution for the 2026 MCM (Mathematical Contest in Modeling) Problem C: "Data With The Stars".

---

## Project Structure

```
MCM/
├── Data Files
│   ├── 2026 MCM.md                 # Problem description
│   ├── 2026_MCM_Problem_C_Data.csv # Original dataset
│   └── requirements.txt            # Python dependencies
│
├── Analysis Code
│   ├── dwts_analysis.py            # Main analysis script
│   └── visualization.py            # Visualization generation
│
├── Results (CSV)
│   ├── processed_data.csv          # Cleaned data with features
│   ├── long_format_data.csv        # Week-by-week format
│   ├── fan_support_estimates.csv   # Monte Carlo estimates
│   ├── method_comparison.csv       # Rank vs Percentage analysis
│   ├── pro_dancer_elo.csv          # Pro dancer ratings
│   ├── fan_stickiness.csv          # Loyalty index
│   ├── momentum_analysis.csv       # Improvement tracking
│   └── fairness_metrics.csv        # Fairness by method
│
├── Visualizations (PNG)
│   ├── fig1_voting_timeline.png    # Method evolution
│   ├── fig2_fan_vote_distribution.png
│   ├── fig3_method_comparison.png
│   ├── fig4_factor_analysis.png
│   ├── fig5_pro_dancer_elo.png
│   ├── fig6_fairness_comparison.png
│   ├── fig7_stickiness_analysis.png
│   ├── fig8_momentum_analysis.png
│   ├── fig9_controversy_cases.png
│   └── fig10_proposed_system.png
│
└── Report Documents
    ├── mcm_report_structure.md     # 25-page report outline
    └── memo_to_producers.md        # Executive memo
```

---

## Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run Analysis
```bash
python dwts_analysis.py
```

### Generate Visualizations
```bash
python visualization.py
```

---

## Key Findings Summary

### 1. Fan Vote Reconstruction
- Successfully estimated fan votes for **2,249 contestant-week** combinations
- **21.05% average acceptance rate** in Monte Carlo simulation
- Uncertainty quantified via 95% confidence intervals

### 2. Voting Method Comparison
| Comparison | Result |
|------------|--------|
| Total events analyzed | 298 |
| Methods agree | 287 (96.3%) |
| Methods differ | 11 (3.7%) |

### 3. Fairness Analysis
| Method | Fairness Score |
|--------|----------------|
| Rank (S1-2) | 0.665 |
| Percentage (S3-27) | 0.869 |
| Rank + Save (S28-34) | **0.882** |

### 4. Top Pro Dancers (by ELO)
1. Derek Hough: 1681 (6 wins)
2. Mark Ballas: 1591 (3 wins)
3. Valentin Chmerkovskiy: 1584 (3 wins)
4. Cheryl Burke: 1578 (2 wins)

### 5. Demographic Impact
- Age <25: Highest fan support (114,815 avg)
- Athletes: Best performing industry
- US-South: Highest regional engagement

---

## Models Implemented

### Model 1: Fan Vote Reconstruction
- **Method:** Monte Carlo Constraint Sampling
- **Approach:** Sample from Dirichlet distribution, filter by elimination constraint
- **Output:** Probability distributions of fan support

### Model 2: Method Comparison
- Rank Method: Combined ranks (lower = better)
- Percentage Method: Combined percentages (higher = better)
- Counterfactual analysis across all seasons

### Model 3: Factor Analysis
- Gender, Age, Industry, Region analysis
- Professional Dancer ELO Rating System
- Fan Stickiness Index
- Momentum/Growth Effect

### Model 4: Fairness Optimization
- Fairness metric: Judge-Placement correlation
- Proposed: Dynamic Weight System
- Proposed: Bottom-3 Judges' Save

---

## Controversy Cases Analyzed

| Celebrity | Season | Issue | Placement |
|-----------|--------|-------|-----------|
| Jerry Rice | 2 | Low scores, 2nd | 2nd |
| Billy Ray Cyrus | 4 | Low scores, survived | 5th |
| Bristol Palin | 11 | 12x lowest, survived | 3rd |
| Bobby Bones | 27 | Low scores, won | **1st** |

---

## Recommendations for Producers

1. **Dynamic Weight System**: Shift judge/fan weights from 40/60 → 50/50 → 60/40 across season
2. **Bottom-3 Judges' Save**: Expand elimination pool for more protection
3. **Strategic Pro Pairing**: Use ELO to create compelling matchups

---

## Technical Details

- **Language:** Python 3.8+
- **Key Libraries:** pandas, numpy, matplotlib, seaborn
- **Monte Carlo Samples:** 5,000 per elimination event
- **Processing Time:** ~15 minutes for full analysis

---

## Files Description

| File | Description |
|------|-------------|
| `dwts_analysis.py` | Main analysis pipeline (800+ lines) |
| `visualization.py` | All figure generation |
| `mcm_report_structure.md` | Full 25-page report framework |
| `memo_to_producers.md` | Executive summary for producers |

---

## License

This project was created for the 2026 Mathematical Contest in Modeling (MCM).

---

## Authors

MCM 2026 Team
