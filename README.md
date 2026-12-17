# 股指期货分钟级策略与回测研究

**Index futures · statistical learning · execution-aware backtesting**

针对 IF、IH、IC、IM 四类股指期货，研究短期方向预测与跨品种残差动量，并在同一连续账户中评估交易成本、保证金、成交容量及跨日持仓的影响。样本覆盖 2020-01-02 至 2026-08-28，原研究使用 305 个物理合约、约 560 万条分钟记录。

本仓库提供研究结果、核心实现及不依赖原始行情的测试。原始市场数据和完整历史复现工程不在公开范围内。

## 研究结果

初始资金 600 万元；两档分钟成交参与率为 1% 和 0.5%，其余主账户参数一致。净收益包含交易成本，最大回撤基于实际模拟分钟权益路径。

| 区间 | 1% 净收益（万元） | 夏普 | 0.5% 净收益（万元） | 夏普 |
|---|---:|---:|---:|---:|
| 2021–2023 开发 | 216.34 | 1.800 | 230.79 | 1.910 |
| 2024 历史验证 | -10.74 | -0.098 | -23.77 | -0.263 |
| 2025–2026-08-28 历史后段 | 120.35 | 1.155 | 90.38 | 0.913 |
| 2021–2026-08-28 全期 | 325.95 | 1.131 | 297.40 | 1.055 |

主账户全期累计收益率 **54.33%**，年化收益率 **8.30%**，分钟最大回撤 **11.79%**，完成交易 **2,678 笔**。全期未达到夏普 1.6 和逐年盈利的研究目标。

![两档账户的年度净收益](figures/annual-pnl.svg)

![开发期资金配置参数面](figures/sharpe-sensitivity.svg)

2024 年主账户毛收益约 3.24 万元，交易成本约 13.98 万元，最终净亏 10.74 万元。收益归因和容量对照说明：预测误差、参考价格收益与实际账户绩效需要分别评价。

![2024 年损益归因](figures/pnl-2024.svg)

## 方法及实现

- **方向预测：** 240 个交易分钟收益，12 个月滚动训练、季度更新、标签成熟检查、训练期缩尾与标准化、跨品种交互岭回归。
- **配对交易：** IF/IH、IC/IF、IM/IC；120 日残差回归、5 日残差累计、阈值 1、计划持有 3 个交易日，整数手名义配平。
- **联合账户：** 18% 模拟保证金率、65% 保证金总预算，方向与配对独立资金槽；同一分钟共享物理合约成交容量，支持逐腿、FIFO、到期交割与跨日持仓。
- **研究检验：** 两档 5×5 参数面、基准账户、特征消融、费用与执行压力、20 日循环区块 Bootstrap。

[完整方法说明](method.md) · [实现与数据说明](docs/implementation.md) · [结果文件说明](results/README.md)

## 代码结构

```text
src/
  direction_core/          # 岭回归与训练样本处理
  rolling_models/         # 标签成熟与训练成员核验
  account_rules/          # 保证金、风险、FIFO 与独立参考计算
  continuous_execution/   # 原分钟撮合核与历史费用
  joint_planning/         # 头寸、成交日志和价格索引
  physical_execution/     # 物理合约行情资格、整数配对
  settlement_core/        # 交割及订单状态结构
  account_evaluation/     # 独立会计核验
  evaluation_core/        # 完成交易与分期统计
tests/                    # 人工行情与确定性检查
results/                  # 历史实验的聚合结果
figures/                  # 年度收益、敏感性及损益归因
```

核心函数从实际课程验收实现中提取，两个小型配置模块仅保留所需常量。公开版本不包含完整行情解码、特征流水线、账户运行编排或真实交割价表。

## 运行公开测试

```bash
python -m venv .venv
# activate the environment first
python -m pip install -r requirements.txt
NUMBA_DISABLE_JIT=1 python -m pytest -q tests
```

Windows PowerShell：先执行 `$env:NUMBA_DISABLE_JIT = "1"`，再运行 `python -m pytest -q tests`。

测试使用人工构造行情和订单，涵盖训练时序、岭回归、保证金、FIFO、费用、整数配对、账户对账，以及原撮合核的完整开平仓路径。它们不代表新的历史策略绩效。首次 JIT 编译大型撮合核需要额外时间；快速测试以解释模式执行。

## 样本边界

2020 年预热，2021–2023 年开发，2024 年历史验证，2025 至 2026-08-28 为固定规格的历史后段评价。此前其他研发曾涉及后段数据，因此**后段不属于研究者未接触过的独立盲测**；本仓库没有前瞻实盘业绩。历史方向模型保留了品种序数替代本品种 15 分钟收益的原实现，修正规格作为独立消融比较，不修改已报告成绩。

**English summary.** A minute-level index-futures research project combining rolling ridge forecasts and cross-index residual momentum in a shared-capital account. The public release includes original execution and accounting components, synthetic tests, and aggregate historical results. Market data and the full research pipeline are excluded. The post-development period is historical, not prospective validation.
