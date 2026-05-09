# 数据流水线说明

本文档描述 `botfarm_AIES_ver2` 项目的完整数据处理流程，涵盖原始数据采集、AI 特征提取、K-means 聚类分析、钱包生命周期采集，以及最终分析输出。

---

## 目录结构

```
data/
├── raw/                              # 原始采集数据
│   ├── pumpfun_data/                 # Dune Analytics 链上数据（预采集）
│   │   ├── creator_summary.csv           # 创作者维度汇总（51,475 个钱包）
│   │   └── >=15.csv                      # 买家暴露数据（购买 ≥15 个代币的钱包）
│   ├── collected_metadata.csv            # pump.fun API 元数据（554,727 个代币）
│   ├── top_holders_sample.csv            # Helius RPC 持仓数据（4,000 个代币，60,818 行）
│   ├── collection_log.txt                # 元数据采集日志
│   ├── collection_progress.csv           # 元数据采集进度检查点
│   ├── holders_rpc_log.txt               # 持仓采集日志
│   ├── holders_rpc_progress.csv          # 持仓采集进度检查点
│   ├── wallet_lifecycle_log.txt          # 钱包生命周期采集日志
│   ├── wallet_lifecycle_progress.csv     # 钱包生命周期采集进度检查点
│   ├── funding_provenance_log.txt        # 资金溯源采集日志
│   ├── funding_provenance_progress.csv   # 资金溯源采集进度检查点
│   └── early_buyers_log.txt              # 早期买家采集日志（未采集到数据）
│
└── processed/                        # 处理后的分析数据
    ├── collected_ai_scores.csv           # 代币级 AI 特征与聚类标签（996,826 行）
    ├── creator_profiles.csv              # 创作者行为画像（50,895 个钱包）
    ├── holder_hhi_by_cluster.csv         # 代币级持仓 HHI（4,000 个代币，按聚类）
    ├── regression_results.txt            # OLS 回归结果（标准化系数）
    ├── kruskal_results.txt               # K-means 聚类 Kruskal-Wallis 检验结果
    ├── analysis_report.txt               # 综合分析报告
    ├── common_phrases.csv                # 代币描述高频短语
    ├── desc_exact_dupes.csv              # 完全重复描述记录
    ├── desc_near_dupes.csv               # 近似重复描述记录
    ├── creator_timing_features.csv       # 创作者发行时序特征（50,895 个钱包）
    ├── token_holder_overlap.csv          # 代币级持仓钱包重叠率（3,998 个代币）
    ├── holder_reuse_by_cluster.csv       # 聚类级持仓钱包复用统计
    ├── creator_funding_provenance.csv    # 创作者钱包启动资金溯源（160 条记录）
    ├── funder_network_stats.csv          # 资金来源方网络统计
    └── creator_wallet_lifecycle.csv      # 创作者钱包生命周期（50,895 个钱包）
```

---

## 数据流程图

```
[Dune Analytics]         [pump.fun API]          [Solana RPC / Helius]
       │                       │                            │
       ▼                       ▼                            ▼
 pumpfun_data/         collect_metadata.py      collect_top_holders_rpc.py
 creator_summary.csv    （约 2 小时）              （约 2 小时，分层抽样）
 >=15.csv                      │                            │
                               ▼                            ▼
                    raw/collected_metadata.csv   raw/top_holders_sample.csv
                       （554,727 个代币）             （4,000 个代币）
                               │
                               ▼
                       run_ai_analysis.py
                   （Promotional-Template 评分 + 创作者特征）
                      /                \
                     ▼                  ▼
     processed/collected_ai_scores.csv  processed/creator_profiles.csv
          （996,826 行，含聚类标签）         （50,895 个创作者钱包）
                     │                              │
          ┌──────────┴──────────┐                   │
          ▼                     ▼                   ▼
 analyze_continuous.py    analyze_holders.py   ┌─────────────────────────┐
 （K-means 聚类 + 回归）    （HHI 持仓分析）     │  overnight collection   │
          │                     │               │  (run_overnight.sh)     │
          ▼                     ▼               │                         │
 processed/regression_*.txt   holder_hhi_*.csv  │  compute_timing_        │
 paper/figures/*.png          figures/*.png     │  features.py            │
                                                │  compute_holder_        │
                                                │  reuse.py               │
                                                │  collect_funding_       │
                                                │  provenance.py          │
                                                │  collect_wallet_        │
                                                │  lifecycle.py           │
                                                └────────────┬────────────┘
                                                             ▼
                                                creator_timing_features.csv
                                                token_holder_overlap.csv
                                                holder_reuse_by_cluster.csv
                                                creator_funding_provenance.csv
                                                funder_network_stats.csv
                                                creator_wallet_lifecycle.csv
```

---

## 各阶段详细说明

### 第一阶段：链上原始数据（预采集，Dune Analytics）

| 文件 | 来源 | 内容 |
|------|------|------|
| `raw/pumpfun_data/creator_summary.csv` | Dune Analytics SQL 查询 | 每个创作者钱包的代币发行数量、首次/末次发行时间、活跃天数 |
| `raw/pumpfun_data/>=15.csv` | Dune Analytics SQL 查询 | 购买了 ≥15 个不同代币的买家钱包及其购买记录（用于买家网络分析） |

**规模**：51,475 个创作者钱包；买家网络包含 497,853 条边。

---

### 第二阶段：代币元数据采集

**脚本**：`collection_scripts/collect_metadata.py`
**数据源**：`https://frontend-api-v3.pump.fun/coins?sort=created_timestamp&order=DESC`

采集字段：

| 字段 | 说明 |
|------|------|
| `token_address` | Solana 代币合约地址（Mint） |
| `token_name` / `token_ticker` | 代币名称与符号 |
| `description` | 项目描述文本（AI 分析的核心输入） |
| `image_uri` | 代币图片 URI |
| `creator_wallet` | 创作者钱包地址 |
| `tokens_created_by_creator` | 同一创作者发行的代币总数 |
| `market_cap` / `usd_market_cap` | 市值（SOL 及 USD） |
| `reply_count` | 社区回复数量 |
| `is_complete` | 是否完成联合曲线毕业（True/False） |
| `created_timestamp` | 代币创建时间戳（毫秒） |

**输出**：`raw/collected_metadata.csv`（554,727 行）
**进度断点续传**：`raw/collection_progress.csv`

---

### 第三阶段：Promotional-Template 评分与创作者聚类

**脚本**：`analyze_scripts/run_ai_analysis.py`
**输入**：`raw/collected_metadata.csv` + `raw/pumpfun_data/creator_summary.csv`

#### 3a. 代币级 Promotional-Template 评分

对每条代币描述文本计算以下特征：

| 特征 | 说明 |
|------|------|
| `is_empty` | 描述是否为空 |
| `ttr` | 词类型-词符比（Type-Token Ratio，文本多样性） |
| `llm_opener_hits` | 程式化开场短语命中数（如 "Introducing…"） |
| `llm_body_hits` | 程式化正文短语命中数（如 "decentralized ecosystem"） |
| `template_hits` | 模板化短语命中数 |
| `desc_ai_score` | **Promotional-Template Score**（0–1）：捕捉程式化、模板化促销文本的词汇特征，而非断言 AI 作者身份 |
| `has_tool_signature` | 图片 URI 是否含 AI 工具标记 |
| `image_reused_by_creator` | 同一创作者是否复用图片 |
| `image_cross_creator` | 图片是否跨创作者共享 |
| `is_exact_desc_dup` | 描述是否与其他代币完全相同 |
| `is_near_desc_dup` | 描述是否与其他代币近似相同 |

> **注**：`desc_ai_score` 原名 "GenAI content score"，已更名为 **Promotional-Template Score**，以准确反映其捕捉的是程式化语言模式，而非经验证的 AI 生成内容检测。

#### 3b. 创作者行为画像

对每个创作者钱包计算：

| 特征 | 说明 |
|------|------|
| `velocity` | 代币发行速率（枚/天） |
| `empty_rate` | 空描述代币占比 |
| `desc_diversity` | 描述文本多样性 |
| `image_diversity` | 图片多样性 |
| `frac_ai` | 创作者级 Promotional-Template Score 均值（`desc_ai_score > 0` 比例） |

#### 3c. K-means 四聚类分类

基于四维特征对创作者进行 K-means 聚类（k=4，StandardScaler，seed=42，n_init=20）：

| 聚类特征 | 说明 |
|----------|------|
| `log_vel` | log(1 + 发行速率) |
| `empty_rate` | 空描述比例 |
| `frac_ai` | 创作者级模板内容占比 |
| `desc_diversity` | 描述多样性 |

聚类命名规则（行为特征，非身份认定）：

| 聚类 | 命名依据 |
|------|------|
| **High-Velocity Bots** | `vel_dune` 中位数最高 |
| **AI-Content Creators** | `frac_ai` 中位数最高（除 HVB） |
| **Organic Creators** | `empty_rate` 中位数最低（除 HVB、AIC） |
| **Passive Launchers** | 其余钱包 |

**Bootstrap 稳定性**：50 次 80% 子样本自助抽样，平均 ARI = 0.990（SD = 0.006，最小值 = 0.980），分区高度可重复。

**聚类规模**：

| 聚类 | 钱包数 |
|------|------|
| High-Velocity Bots | 9,725 |
| Passive Launchers | 15,985 |
| AI-Content Creators | 4,766 |
| Organic Creators | 20,419 |
| **合计** | **50,895** |

**输出**：
- `processed/collected_ai_scores.csv`（996,826 行，含聚类标签及所有特征）
- `processed/creator_profiles.csv`（50,895 个创作者钱包行为画像）

---

### 第四阶段：持仓集中度采集

**脚本**：`collection_scripts/collect_top_holders_rpc.py`
**数据源**：Helius RPC（`https://mainnet.helius-rpc.com/?api-key=...`）
**方法**：`getTokenLargestAccounts` + `getTokenSupply` Solana JSON-RPC 调用

**抽样策略**：每聚类各约 1,000 个代币，按 `reply_count > 0` 优先排序分层抽样，共 4,000 个代币。

计算字段：

| 字段 | 说明 |
|------|------|
| `top1_pct` | 最大持仓钱包占总供应量比例（%） |
| `top5_pct` | 前 5 大钱包合计占比（%） |
| `top10_pct` | 前 10 大钱包合计占比（%） |
| `hhi` | Herfindahl-Hirschman 指数（0–10,000） |

**输出**：
- `raw/top_holders_sample.csv`（60,818 行持仓明细）
- `processed/holder_hhi_by_cluster.csv`（4,000 个代币级 HHI）

---

### 第五阶段：统计分析与图表生成

#### 5a. K-means 聚类分析与回归

**脚本**：`analyze_scripts/analyze_continuous.py`
**输入**：`processed/collected_ai_scores.csv` + `processed/creator_profiles.csv`

- K-means 四聚类描述统计表
- Kruskal-Wallis 检验（回复数、市值、模板得分等跨聚类差异）→ `processed/kruskal_results.txt`
- OLS 回归（结果变量：log 回复数、log 市值、毕业概率；预测变量：标准化模板得分、`empty_rate`、log 发行速率）→ `processed/regression_results.txt`
- 生成图表 → `paper/figures/`

#### 5b. 持仓 HHI 分析

**脚本**：`analyze_scripts/analyze_holders.py`
**输入**：`processed/holder_hhi_by_cluster.csv`

- 各聚类 HHI 描述统计
- Kruskal-Wallis + Mann-Whitney U 检验
- 生成图表 → `paper/figures/hhi_by_cluster.png`

#### 5c. 鲁棒性验证

**脚本**：`analyze_scripts/validate_robustness.py`

- Bootstrap ARI 稳定性分析（50 次，80% 子样本）
- K 选择指标（Silhouette、Calinski-Harabasz，k=2–8）
- 特征消融实验（逐一删除聚类特征后的 ARI）
- Logistic 回归（二元毕业结果，用于验证 OLS LPM 稳健性）
- 月份固定效应回归（控制时间趋势）

---

### 第六阶段：补充数据采集（一次性隔夜采集）

**统一运行脚本**：`run_overnight.sh`（约 9–11 小时）

#### 6a. 发行时序特征

**脚本**：`analyze_scripts/compute_timing_features.py`
**输入**：`processed/collected_ai_scores.csv`（`created_timestamp` 字段）
**运行时间**：约 2 分钟（纯计算，无网络请求）

计算字段（创作者级）：

| 字段 | 说明 |
|------|------|
| `median_interlaunch_sec` | 相邻发行时间间隔中位数（秒） |
| `interlaunch_cv` | 发行间隔变异系数（std/mean） |
| `burstiness` | 突发性指数 = (σ−μ)/(σ+μ)，负值表示比泊松过程更规律 |
| `launch_hour_entropy` | 发行小时分布香农熵（bits），高 = 全天均匀分布 |
| `launch_weekend_frac` | 周末（周六/日）发行占比 |
| `daily_peak_launches` | 单日最大发行数量 |
| `active_span_days` | 首次至末次发行跨越天数 |

**关键发现**：

| 聚类 | 中位间隔 | 小时熵 | 周末占比 | 单日峰值 |
|------|------|------|------|------|
| High-Velocity Bots | **309 秒** | **1.97**（集中） | **0%** | **17** |
| AI-Content Creators | 574 秒 | 2.36 | 10% | 12 |
| Passive Launchers | 4,561 秒 | 2.94 | 20% | 7 |
| Organic Creators | 6,509 秒 | 2.98 | 21% | 6 |

> HVB 具有最低小时熵（发行集中于特定时段）且从不在周末发行，提示为人工操控工具而非全自动机器人。

**输出**：`processed/creator_timing_features.csv`（50,895 行）

---

#### 6b. 持仓钱包重叠分析

**脚本**：`analyze_scripts/compute_holder_reuse.py`
**输入**：`raw/top_holders_sample.csv`
**运行时间**：约 32 秒（纯计算，无网络请求）

计算字段：

| 字段 | 说明 |
|------|------|
| `same_creator_holder_overlap` | 该代币持仓中出现在同一创作者其他代币中的钱包比例 |
| `top1_is_creator` | 第一大持仓钱包是否为创作者本人 |
| `wallet_reuse_rate` | 1 − (唯一钱包数 / 总持仓席位数) |

**关键发现**：60,818 个持仓席位中唯一钱包数同为 60,818，所有聚类钱包复用率均为 0——不存在跨代币的持仓钱包循环复用现象，创作者也从不持有自身代币的第一大持仓席位。

**输出**：
- `processed/token_holder_overlap.csv`（3,998 行）
- `processed/holder_reuse_by_cluster.csv`（4 行聚类汇总）

---

#### 6c. 创作者钱包资金溯源

**脚本**：`collection_scripts/collect_funding_provenance.py`
**数据源**：Helius RPC（`getSignaturesForAddress` + `getTransaction`）
**抽样**：每聚类各 200 个钱包（800 个合计），`np.random.default_rng(42)`
**运行时间**：约 23 分钟（REQUEST_DELAY=0.40s，BACKOFF_429=45s）

算法：
1. 获取钱包在首次代币发行前的最近 100 条交易签名
2. 对每条签名调用 `getTransaction`，查找净 SOL 流入 ≥ 0.005 SOL 的转账
3. 记录资金来源方（余额降幅最大的账户）、金额及距首次发行的时间差

**关键发现**（每聚类 200 个样本）：

| 聚类 | 有资金记录比例 | 中位 SOL | 中位发行前时间 |
|------|------|------|------|
| AI-Content Creators | **15.5%** | 1.04 SOL | 18 分钟前 |
| High-Velocity Bots | 8.0% | 1.38 SOL | 31 分钟前 |
| Passive Launchers | 3.0% | 1.93 SOL | 25 分钟前 |
| Organic Creators | 2.0% | 1.99 SOL | 1.5 小时前 |

> 仅发现 1 个资金来源方为 ≥2 个创作者提供启动资金（跨 AIC 与 HVB 聚类，合计 ~5 SOL），未发现集中化资金基础设施。

**输出**：
- `processed/creator_funding_provenance.csv`（160 条资金记录）
- `processed/funder_network_stats.csv`（按资金来源方汇总）

---

#### 6d. 钱包生命周期采集

**脚本**：`collection_scripts/collect_wallet_lifecycle.py`
**数据源**：Helius RPC（`getSignaturesForAddress`，每钱包最多 100 条签名）
**覆盖范围**：全量 50,895 个创作者钱包
**运行时间**：约 12.6 小时（REQUEST_DELAY=0.30s）

计算字段：

| 字段 | 说明 |
|------|------|
| `wallet_age_days` | 最早至最新签名的时间跨度（天） |
| `tx_count_in_sample` | 返回签名数（上限 100，活跃钱包会饱和） |
| `had_prior_activity` | 是否存在早于首次代币发行的交易记录 |
| `days_wallet_to_launch` | 从最早已知签名到首次代币发行的天数 |
| `is_likely_fresh` | `wallet_age_days < 14`（目的性新建钱包） |

**关键发现**（全量 50,895 个钱包）：

| 聚类 | 中位钱包年龄 | 新建比例（<14天） | 有先验活动 |
|------|------|------|------|
| High-Velocity Bots | **7.1 天** | **55%** | 11.5% |
| AI-Content Creators | 22.3 天 | 46% | **16%** |
| Passive Launchers | 41.3 天 | 34% | 2% |
| Organic Creators | 62.2 天 | 28% | 3.4% |

> HVB 钱包中 55% 为新建（<14天），支持"一次性目的性钱包"假设。AIC 钱包先验活动率最高（16%），提示其钱包在加入 Pump.fun 之前已有其他 Solana 使用历史。

**输出**：`processed/creator_wallet_lifecycle.csv`（50,895 行）

---

#### 6e. 早期买家采集（未采集到数据）

**脚本**：`collection_scripts/collect_early_buyers.py`
**计划数据源**：`https://frontend-api-v3.pump.fun/trades/all/{mint}`
**结果**：HHI 样本中全部 4,000 个代币均返回 HTTP 404

> 这些代币均为较早采集的历史数据，已完成联合曲线毕业（迁移至 Raydium）或被下架，不再出现在 Pump.fun API 中。早期买家分析需针对新近发行代币重新采集。

---

## 完整执行顺序

```bash
# ── 阶段 1–3：元数据采集与 AI 特征提取 ──────────────────────────────────────
python3 collection_scripts/collect_metadata.py          # ~2 小时
python3 analyze_scripts/run_ai_analysis.py              # ~20 分钟

# ── 阶段 4：持仓采集 ──────────────────────────────────────────────────────────
export RPC_URL="https://mainnet.helius-rpc.com/?api-key=YOUR_KEY"
python3 collection_scripts/collect_top_holders_rpc.py   # ~2 小时

# ── 阶段 5：分析与回归 ────────────────────────────────────────────────────────
python3 analyze_scripts/analyze_continuous.py           # ~5 分钟
python3 analyze_scripts/analyze_holders.py              # ~5 分钟
python3 analyze_scripts/validate_robustness.py          # ~10 分钟

# ── 阶段 6：补充采集（隔夜一次性运行）────────────────────────────────────────
export PUMPFUN_JWT="YOUR_JWT"     # 可选，用于 Pump.fun API 认证
bash run_overnight.sh             # ~9–11 小时（含断点续传）
```

> **所有采集脚本均支持断点续传**：中断后重新运行会从进度检查点继续，不重复已完成的请求。

---

## 关键数值

| 指标 | 数值 |
|------|------|
| 代币总数（元数据采集） | 554,727 |
| 代币总数（含毕业数据，AI 分析） | 996,826 |
| 创作者钱包总数 | 50,895 |
| K-means 聚类数（k） | 4 |
| Bootstrap ARI 均值（50 次自助抽样） | 0.990（SD=0.006） |
| 聚类特征 | log_vel, empty_rate, frac_ai, desc_diversity |
| 持仓分析代币数（每聚类约 1,000） | 4,000 |
| 持仓明细行数 | 60,818 |
| 买家网络边数（Dune 数据） | 497,853 |
| 资金溯源采样钱包数 | 800（每聚类 200） |
| 资金溯源事件数 | 160 |
| 钱包生命周期采集覆盖率 | 50,895 / 50,895（100%） |
| HVB 新建钱包比例（<14 天） | 55% |
| 跨代币持仓钱包复用率 | 0%（60,818 持仓席位全部唯一） |
