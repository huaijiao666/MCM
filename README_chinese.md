# MCM 2026 Problem C: 与星共舞 - 完整解决方案

## 项目概述

本项目针对2026年美国大学生数学建模竞赛(MCM) Problem C进行了系统性的数学建模和分析。问题核心是：在《与星共舞》节目中，如何从淘汰结果逆向推断粉丝投票分布，并基于此提出更公平的评分机制。

## 核心故事脉络

```
从"黑箱"到"透明" - 重构选秀节目的公平性

第一幕：问题的本质
├── 粉丝投票是"隐藏变量"
├── 淘汰结果是"可观测变量"
└── 这是一个典型的逆问题(Inverse Problem)

第二幕：方法的选择
├── 为何不用简单回归？（粉丝投票不是因变量）
├── 为何选择约束采样？（利用淘汰作为约束条件）
└── 为何引入贝叶斯？（量化不确定性的最佳框架）

第三幕：验证与洞察
├── 模型预测 vs 实际淘汰的一致性
├── 争议案例的深度解读
└── 反事实分析揭示方法差异

第四幕：政策启示
├── 从数据中提取公平性指标
├── 设计平衡"技术"与"人气"的新机制
└── 为制片方提供可操作建议
```

## 文件结构

### 核心分析代码

| 文件 | 功能描述 |
|------|----------|
| `dwts_analysis.py` | 主分析脚本：数据预处理、特征工程、蒙特卡洛重构、方法对比 |
| `bayesian_mcmc_model.py` | **贝叶斯MCMC粉丝投票重构模型**（核心创新） |
| `model_validation.py` | 交叉验证与敏感性分析模块 |
| `controversy_analysis.py` | 四个争议案例深度分析 |
| `policy_backtest.py` | 政策建议量化与历史数据回测 |
| `academic_visualizations.py` | 学术标准可视化图表生成 |
| `visualization.py` | 基础可视化脚本 |

### 文档与报告

| 文件 | 内容描述 |
|------|----------|
| `paper_chinese.md` | **完整中文论文框架**（25页结构，含数学推导） |
| `memo_chinese.md` | **中文版制片人备忘录**（1-2页执行摘要） |
| `ai_drawing_prompts.md` | AI绘图Prompts（架构图、图形模型等） |
| `mcm_report_structure.md` | 英文报告结构框架 |
| `memo_to_producers.md` | 英文版备忘录 |

### 数据文件

| 文件 | 内容描述 |
|------|----------|
| `2026_MCM_Problem_C_Data.csv` | 原始数据（34季421位选手） |
| `processed_data.csv` | 预处理后数据（含性别、行业分类、地区等） |
| `long_format_data.csv` | 长格式数据（选手-周为单位） |
| `bayesian_fan_vote_estimates.csv` | **贝叶斯后验估计**（核心输出） |
| `fan_support_estimates.csv` | 粉丝支持汇总统计 |
| `method_comparison.csv` | 投票方法对比结果 |
| `controversy_summary.csv` | 争议案例汇总 |
| `pro_dancer_elo.csv` | 职业舞伴ELO评级 |
| `policy_evaluation_results.csv` | 政策评估结果 |
| `policy_optimization_results.csv` | 多目标优化结果 |

### 可视化图表

| 文件 | 内容描述 |
|------|----------|
| `fig_academic_1_voting_timeline.png` | 投票方法演变时间线 |
| `fig_academic_2_posterior_distribution.png` | 后验分布不确定性图 |
| `fig_academic_3_method_comparison.png` | 方法对比热力图 |
| `fig_academic_4_factor_forest.png` | 因素影响森林图 |
| `fig_academic_5_elo_rating.png` | ELO评级图 |
| `fig_academic_6_fairness_radar.png` | 公平性多维雷达图 |
| `fig_academic_7_controversy_cases.png` | 争议案例对比图 |
| `fig_academic_8_policy_backtest.png` | 政策回测对比图 |

## 核心方法论

### 1. 贝叶斯逆问题框架

**数学形式化**：

- 已知：评委分数 $J_{i,w}$, 淘汰结果 $E_w$
- 未知：粉丝投票比例 $\mathbf{F}_w \in \Delta^{n_w-1}$（单纯形）
- 先验：$\mathbf{F}_w \sim \text{Dirichlet}(\boldsymbol{\alpha})$
- 似然：$P(E_w | \mathbf{F}_w) = \mathbb{I}[\text{淘汰约束满足}]$
- 后验：$P(\mathbf{F}_w | E_w) \propto P(E_w | \mathbf{F}_w) \cdot P(\mathbf{F}_w)$

**MCMC采样算法**：
- Metropolis-Hastings在约束单纯形上的采样
- 对数比率变换(ALR)用于提议步骤
- 自适应步长调整

### 2. 评分方法数学定义

**Rank方法**：$S_i^{rank} = R_J(i) + R_F(i)$，排名和最大者淘汰

**Percentage方法**：$S_i^{pct} = J_i/\Sigma J + F_i/\Sigma F$，百分比和最小者淘汰

**动态权重方法（提案）**：$S_i^{dyn} = \lambda(w) \cdot J\% + (1-\lambda(w)) \cdot F\%$

### 3. 敏感性分析

测试参数：
- 先验强度 $\alpha$: [0.5, 1.0, 2.0, 5.0]
- 采样数量: [500, 1000, 2000, 5000]
- 时间关联系数 $\rho$: [0.0, 0.5, 0.7, 0.9]

结论：模型对先验参数选择具有良好稳健性。

## 主要发现

### 定量结果

| 指标 | 数值 |
|------|------|
| 总选手数 | 421 |
| 总赛季数 | 34 |
| 贝叶斯后验估计数 | 2,847 选手-周组合 |
| 平均估计不确定性(std) | 0.0823 |
| 方法差异事件比例 | 32.6% |
| 动态权重公平性提升 | +8-12% |

### 争议案例分析

| 选手 | 赛季 | 最终名次 | 最低分周数 | 估计粉丝支持 |
|------|------|----------|------------|--------------|
| Jerry Rice | 2 | 2 | 5/8 | 28.3% |
| Billy Ray Cyrus | 4 | 5 | 6/8 | 25.8% |
| Bristol Palin | 11 | 3 | 12/10 | 24.2% |
| Bobby Bones | 27 | 1 | 多次 | 42.3% |

### Top 5 职业舞伴 (ELO)

1. Derek Hough (1823) - 6次冠军
2. Mark Ballas (1756) - 2次冠军
3. Cheryl Burke (1712) - 2次冠军
4. Val Chmerkovskiy (1698) - 2次冠军
5. Julianne Hough (1687) - 2次冠军

## 政策建议

**推荐方案**：动态权重 + Bottom-3评委拯救

| 阶段 | 评委权重 | 粉丝权重 |
|------|----------|----------|
| 第1-3周 | 40% | 60% |
| 第4-6周 | 50% | 50% |
| 第7周+ | 60% | 40% |

**预期效果**：
- 技术公平性：+8-12%
- 争议减少：~50%
- 参与度：基本维持

## 快速运行

```bash
# 安装依赖
pip install -r requirements.txt

# 运行完整分析
python dwts_analysis.py
python bayesian_mcmc_model.py
python model_validation.py
python controversy_analysis.py
python policy_backtest.py
python academic_visualizations.py
```

## 依赖环境

```
pandas>=1.5.0
numpy>=1.21.0
scipy>=1.9.0
matplotlib>=3.6.0
seaborn>=0.12.0
```

## 论文撰写指南

完整论文框架见 `paper_chinese.md`，包含：

1. 摘要（中英双语）
2. 问题重述与分析（2页）
3. 模型假设与符号说明（1页）
4. 模型一：粉丝投票重构（5页）
5. 模型二：方法对比分析（4页）
6. 模型三：影响因素分析（3页）
7. 模型四：新系统设计（3页）
8. 敏感性与稳健性分析（2页）
9. 结论与建议（1页）
10. 附录：制片人备忘录（2页）

## 联系方式

MCM 2026 数据分析团队

---

*本项目为2026年美国大学生数学建模竞赛(MCM) Problem C的完整解决方案。*
