# Raw Data Inventory

All data collected for the `botfarm_AIES_ver2` project. Organized by data source.

---

## 1. Dune Analytics

### 1a. `data/raw/pumpfun_data/creator_summary.csv`

| 属性 | 值 |
|------|-----|
| 来源 | Dune Analytics SQL 查询（手动导出） |
| 行数 | 51,475 |
| 文件大小 | 4.5 MB |
| 时间范围 | 2024-01-14 → 2026-04-04 |
| 筛选条件 | 在 Pump.fun 上发行 ≥19 个代币的创作者钱包 |

**字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `creator_wallet` | string | Solana 钱包地址 |
| `tokens_created` | int | 该创作者发行的代币总数（范围：19–30,660） |
| `first_launch` | datetime | 首次代币发行时间（UTC） |
| `last_launch` | datetime | 最近代币发行时间（UTC） |
| `active_days` | int | 首次至末次发行的天数跨度 |

---

### 1b. `data/raw/pumpfun_data/>=15.csv`

| 属性 | 值 |
|------|-----|
| 来源 | Dune Analytics SQL 查询（手动导出） |
| 行数 | 13,200 |
| 文件大小 | 1.6 MB |
| 时间范围 | 2025-11-05 → 2026-04-05 |
| 筛选条件 | 购买过 ≥15 个不同 Pump.fun 代币的买家钱包 |

**字段（原始列名为 tablescraper 占位符，实际含义如下）：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `wallet` | string | Solana 钱包地址 |
| `tokens_bought` | int | 购买的不同代币数（范围：15–34,269） |
| `unique_tokens` | int | 唯一代币数 |
| `total_sol_spent` | float | 累计消耗 SOL |
| `avg_sol_per_token` | float | 平均每代币消耗 SOL |
| `first_purchase` | datetime | 首次购买时间（UTC） |
| `last_purchase` | datetime | 最近购买时间（UTC） |
| `label` | string | 钱包标签（`serial_victim` / `multi_operator_mid`） |

---

## 2. Pump.fun API

**接口**：`https://frontend-api-v3.pump.fun`

### 2a. `data/raw/collected_metadata.csv`

| 属性 | 值 |
|------|-----|
| 来源 | `GET /coins?sort=created_timestamp&order=DESC` |
| 采集脚本 | `collection_scripts/collect_metadata.py` |
| 行数 | 554,727（含表头共 554,728 行） |
| 文件大小 | 194 MB |
| 时间范围 | 2024-01-25 → 2026-04-27 |
| 采集日期 | 2026-04-27 |
| 唯一创作者钱包 | 28,322 |
| 毕业（bonding curve 完成）率 | 2.04% |
| 有回复（reply_count > 0）率 | 66.07% |
| 进度检查点 | `data/raw/collection_progress.csv`（28,563 行） |

**字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `token_address` | string | Solana 代币合约地址（Mint） |
| `token_name` | string | 代币名称 |
| `token_ticker` | string | 代币符号 |
| `description` | string | 项目描述文本 |
| `image_uri` | string | 代币图片 URI |
| `creator_wallet` | string | 创作者钱包地址 |
| `tokens_created_by_creator` | int | 同一创作者发行的代币总数 |
| `market_cap` | float | 市值（SOL） |
| `usd_market_cap` | float | 市值（USD） |
| `reply_count` | int | 社区回复数量 |
| `created_timestamp` | int | 创建时间戳（毫秒，Unix epoch） |
| `is_complete` | bool | 是否完成 bonding curve 毕业 |
| `total_supply` | int | 代币总供应量 |
| `website` | string | 官网链接（可为空） |
| `telegram` | string | Telegram 链接（可为空） |
| `twitter` | string | Twitter 链接（可为空） |
| `nsfw` | bool | 是否标记为 NSFW |

---

## 3. Solana RPC — Helius

**节点**：`https://mainnet.helius-rpc.com/?api-key=...`
**网络**：Solana mainnet-beta

### 3a. `data/raw/top_holders_sample.csv`

| 属性 | 值 |
|------|-----|
| 来源 | `getTokenLargestAccounts` + `getTokenSupply` JSON-RPC |
| 采集脚本 | `collection_scripts/collect_top_holders_rpc.py` |
| 行数 | 60,818 |
| 文件大小 | 13 MB |
| 覆盖代币数 | 3,998 |
| 每代币最多持仓行数 | 20（Top-20 holders） |
| 采集日期 | 2026-04-28 04:53 → 06:44 UTC |
| 进度检查点 | `data/raw/holders_rpc_progress.csv`（4,000 行） |

**字段（无表头，按位置）：**

| 位置 | 字段名 | 类型 | 说明 |
|------|--------|------|------|
| 0 | `token_address` | string | 代币合约地址 |
| 1 | `quadrant` | string | 所属象限标签（历史遗留字段） |
| 2 | `creator_wallet` | string | 创作者钱包地址 |
| 3 | `empty_rate` | float | 创作者空描述比例 |
| 4 | `frac_ai` | float | 创作者模板内容占比 |
| 5 | `holder_count` | int | 代币持仓账户总数 |
| 6 | `is_complete` | bool | 是否毕业 |
| 7 | `rank` | int | 持仓排名（1–20） |
| 8 | `holder_wallet` | string | 持仓钱包地址 |
| 9 | `raw_amount` | int | 持仓原始数量（最小单位） |
| 10 | `pct_supply` | float | 占总供应量百分比 |
| 11 | `collected_at` | datetime | 采集时间戳（ISO 8601） |

---

### 3b. `data/processed/creator_wallet_lifecycle.csv`

| 属性 | 值 |
|------|-----|
| 来源 | `getSignaturesForAddress` JSON-RPC |
| 采集脚本 | `collection_scripts/collect_wallet_lifecycle.py` |
| 行数 | 50,895 |
| 文件大小 | 6.0 MB |
| 覆盖钱包数 | 50,895（全量创作者钱包） |
| 每钱包 RPC 调用数 | 1（最多返回 100 条签名） |
| 采集日期 | 2026-04-29 02:41 → 15:15 UTC |
| 进度检查点 | `data/raw/wallet_lifecycle_progress.csv`（50,896 行） |

**字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `creator_wallet` | string | 钱包地址 |
| `cluster` | string | K-means 聚类标签 |
| `first_launch_ts` | float | 首次代币发行时间戳（Unix 秒） |
| `tx_count_in_sample` | int | 采样返回的交易签名数（上限 100） |
| `oldest_sig_blocktime` | int | 样本中最早签名的 blockTime（Unix 秒） |
| `newest_sig_blocktime` | int | 样本中最新签名的 blockTime（Unix 秒） |
| `wallet_age_days` | float | `(newest - oldest) / 86400`（天） |
| `had_prior_activity` | bool | 是否存在早于 `first_launch_ts` 的签名 |
| `days_wallet_to_launch` | float | 最早签名到首次发行的天数（仅 had_prior=True 时有值） |
| `is_likely_fresh` | bool | `wallet_age_days < 14` |

**聚合统计：**

| 聚类 | 中位钱包年龄（天） | is_likely_fresh 比例 | had_prior_activity 比例 |
|------|------|------|------|
| High-Velocity Bots | 7.1 | 55% | 12% |
| AI-Content Creators | 22.3 | 46% | 16% |
| Passive Launchers | 41.3 | 34% | 2% |
| Organic Creators | 62.2 | 28% | 3% |

---

### 3c. `data/processed/creator_funding_provenance.csv`

| 属性 | 值 |
|------|-----|
| 来源 | `getSignaturesForAddress` + `getTransaction` JSON-RPC |
| 采集脚本 | `collection_scripts/collect_funding_provenance.py` |
| 行数 | 160（资金事件） |
| 文件大小 | 39 KB |
| 覆盖创作者钱包数 | 57（有资金记录）/ 800（采样） |
| 采样策略 | 每聚类随机抽取 200 个钱包（seed=42） |
| 筛选条件 | 净 SOL 流入 ≥ 0.005 SOL，发生在首次代币发行之前 |
| 采集日期 | 2026-04-29 01:20 → 01:43 UTC |
| 进度检查点 | `data/raw/funding_provenance_progress.csv`（801 行） |

**字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `creator_wallet` | string | 被资助的创作者钱包 |
| `cluster` | string | K-means 聚类标签 |
| `first_launch_ts` | float | 首次代币发行时间戳（Unix 秒） |
| `funder_wallet` | string | 资金来源方钱包（SOL 减少最多的账户） |
| `lamports_received` | int | 收到的 lamports 数量 |
| `sol_received` | float | 收到的 SOL 数量（范围：0.05–59.11 SOL） |
| `funding_blocktime` | int | 转账交易的 blockTime（Unix 秒） |
| `seconds_before_launch` | float | 距首次发行的秒数（范围：7s–543,962s） |
| `funding_tx_signature` | string | 转账交易签名 |

**衍生文件**：`data/processed/funder_network_stats.csv`（154 行）
- 字段：`funder_wallet`, `n_creators_funded`, `clusters_funded`, `total_sol_sent`, `mean_seconds_before`

---

## 4. 计算派生（无网络请求）

### 4a. `data/processed/collected_ai_scores.csv`

| 属性 | 值 |
|------|-----|
| 来源 | 对 `collected_metadata.csv` 进行文本特征提取 |
| 生成脚本 | `analyze_scripts/run_ai_analysis.py` |
| 行数 | 996,826 |
| 文件大小 | 323 MB |
| 生成日期 | 2026-04-28 |

**字段（完整列表）：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `token_address` | string | 代币合约地址 |
| `creator_wallet` | string | 创作者钱包地址 |
| `token_name` / `token_ticker` | string | 代币名称与符号 |
| `description` | string | 原始描述文本 |
| `created_timestamp` | int | 创建时间戳（毫秒） |
| `market_cap` | float | 市值（SOL） |
| `usd_market_cap` | float | 市值（USD） |
| `reply_count` | int | 社区回复数 |
| `is_complete` | bool | 是否毕业 |
| `is_empty` | bool | 描述是否为空 |
| `length` | int | 描述字符数 |
| `word_count` | int | 描述词数 |
| `ttr` | float | Type-Token Ratio（词汇多样性） |
| `avg_word_len` | float | 平均词长 |
| `has_url` | bool | 描述中是否包含 URL |
| `desc_hash` | string | 描述内容哈希（用于重复检测） |
| `has_tool_signature` | bool | 图片 URI 是否含 AI 工具标记 |
| `llm_opener_hits` | bool | 是否命中程式化开场短语 |
| `llm_opener_count` | int | 程式化开场短语命中数 |
| `llm_body_hits` | bool | 是否命中程式化正文短语 |
| `llm_body_count` | int | 程式化正文短语命中数 |
| `template_hits` | bool | 是否命中模板短语 |
| `template_count` | int | 模板短语命中数 |
| `desc_ai_score` | float | Promotional-Template Score（0–1） |
| `image_empty` | bool | 图片 URI 是否为空 |
| `image_has_tool_sig` | bool | 图片 URI 是否含工具签名 |
| `image_reused_by_creator` | bool | 同一创作者是否复用该图片 |
| `image_cross_creator` | bool | 该图片是否被多个创作者使用 |
| `is_exact_desc_dup` | bool | 是否与其他代币描述完全相同 |
| `is_near_desc_dup` | bool | 是否与其他代币描述近似相同 |
| `tokens_created_by_creator` | int | 同一创作者代币总数 |
| `is_automated` | bool | 是否判定为自动化创作者（历史遗留字段） |
| `creator_cluster` | int | K-means 聚类编号（0–3） |
| `class_label` | string | 聚类名称标签 |

---

### 4b. `data/processed/creator_profiles.csv`

| 属性 | 值 |
|------|-----|
| 来源 | 对 `collected_ai_scores.csv` 按 `creator_wallet` 聚合 |
| 生成脚本 | `analyze_scripts/run_ai_analysis.py` |
| 行数 | 50,895 |
| 文件大小 | 5.2 MB |

包含每个创作者钱包的聚合行为特征，包括 `empty_rate`、`desc_diversity`、`image_diversity`、`frac_ai`（模板内容占比）等。

---

### 4c. `data/processed/creator_timing_features.csv`

| 属性 | 值 |
|------|-----|
| 来源 | 对 `collected_ai_scores.csv` 中 `created_timestamp` 进行时序计算 |
| 生成脚本 | `analyze_scripts/compute_timing_features.py` |
| 行数 | 50,895 |
| 文件大小 | 8.3 MB |
| 生成日期 | 2026-04-29 |

**字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `creator_wallet` | string | 钱包地址 |
| `n_launches` | int | 数据集中的代币发行总数（中位数 20，上限 20） |
| `median_interlaunch_sec` | float | 相邻发行时间间隔中位数（秒） |
| `mean_interlaunch_sec` | float | 相邻发行时间间隔均值（秒） |
| `interlaunch_cv` | float | 发行间隔变异系数（std / mean） |
| `burstiness` | float | 突发性指数 = (σ−μ)/(σ+μ） |
| `launch_hour_entropy` | float | 发行小时分布香农熵（bits，最大 log₂24 ≈ 4.58） |
| `launch_weekend_frac` | float | 周末发行占比（0–1） |
| `daily_peak_launches` | int | 单日最大发行数量 |
| `active_span_days` | float | 首次至末次发行的天数跨度 |

---

### 4d. `data/processed/token_holder_overlap.csv` + `holder_reuse_by_cluster.csv`

| 属性 | 值 |
|------|-----|
| 来源 | 对 `top_holders_sample.csv` 进行集合运算 |
| 生成脚本 | `analyze_scripts/compute_holder_reuse.py` |
| token_holder_overlap 行数 | 3,998 |
| holder_reuse_by_cluster 行数 | 4（每聚类一行） |

`token_holder_overlap.csv` 字段：`token_address`, `creator_wallet`, `cluster`, `n_holders`, `same_creator_holder_overlap`, `top1_is_creator`

---

## 5. 采集失败 / 数据不可用

### `data/processed/early_buyer_data.csv`

| 属性 | 值 |
|------|-----|
| 计划来源 | `GET /trades/all/{mint}` — Pump.fun API |
| 采集脚本 | `collection_scripts/collect_early_buyers.py` |
| 结果 | **全部 3,998 个代币返回 HTTP 404** |
| 原因 | HHI 样本代币均为历史数据，已完成 bonding curve 毕业迁移至 Raydium 或被下架，不再出现在 Pump.fun API 中 |
| 进度检查点 | `data/raw/early_buyers_progress.csv`（3,999 行，记录尝试过的代币） |

---

## 数据规模汇总

| 数据集 | 来源 | 行数 | 时间范围 |
|--------|------|------|---------|
| `pumpfun_data/creator_summary.csv` | Dune Analytics | 51,475 | 2024-01-14 → 2026-04-04 |
| `pumpfun_data/>=15.csv` | Dune Analytics | 13,200 | 2025-11-05 → 2026-04-05 |
| `collected_metadata.csv` | Pump.fun API | 554,727 | 2024-01-25 → 2026-04-27 |
| `collected_ai_scores.csv` | 计算派生 | 996,826 | — |
| `top_holders_sample.csv` | Helius RPC | 60,818 | 2026-04-28 |
| `creator_wallet_lifecycle.csv` | Helius RPC | 50,895 | 2026-04-29 |
| `creator_funding_provenance.csv` | Helius RPC | 160 | 2026-04-29 |
| `creator_timing_features.csv` | 计算派生 | 50,895 | — |
| `token_holder_overlap.csv` | 计算派生 | 3,998 | — |
| `creator_profiles.csv` | 计算派生 | 50,895 | — |
