# 接口与数据契约规范 (`SPEC`)

## 1. 领域输入数据模型

凝固浴与丝束牵伸采样记录包含以下字段：

| 字段 | 类型 | 物理含义 | 约束 |
|---|---|---|---|
| `sample_id` | `str` | 采样流水号 | 非空，同一批次内唯一 |
| `lane_id` | `str` | 凝固浴通道 / 纺位编号 | 如 `lane-A1`..`lane-D4` |
| `assay_ts_ms` | `int` | 采样或化验时间戳（毫秒） | 受时间窗 `[window_start_ms - late_grace_ms, window_end_ms]` 约束 |
| `dmso_pct` | `float` | 凝固浴 DMSO 质量分数（%） | 有效范围 `[0.0, 100.0]`；越界或非有限值视为异常哨兵 |
| `bath_temp_c` | `float` | 凝固浴液温（摄氏度） | 有限实数 |
| `tow_tension_cn` | `float` | 丝束牵伸张力（cN） | 哨兵值（`<= -999.0` 或 `>= 99999.0`）与非有限值被隔离 |
| `draw_ratio` | `float` | 牵伸倍率 | 正有限实数 |
| `break_risk_label` | `float` | 断丝风险观测标签（0..1） | 有限实数 |

## 2. 时间窗与填充掩码语义

- **时间窗边界保护**：`assay_ts_ms > window_end_ms` 的超前化验记录直接阻断，禁止未来窗数据泄漏进当前批次统计；`assay_ts_ms < window_start_ms - late_grace_ms` 的过期样本标记拒绝。
- **填充槽位与哨兵隔离**：微批对齐产生的补齐槽位标记 `is_pad = True`，断线张力计读数与非有限读数标记 `is_sentinel = True`。两类无效槽位在特征统计、梯度累加与样本权重求和中贡献严格为零。

## 3. HTTP 接口契约

### `GET /healthz`
返回 `200 OK` 及当前数据库状态、活跃 `rule_version` 与 `revision`。

### `GET /routes`
返回已注册的 HTTP 方法与路径列表。

### `GET /api/v1/aramid/state`
返回当前模型参数向量、累积步数、活跃规则版本、被隔离纺位列表与最近检查点摘要。

### `POST /api/v1/aramid/batches`
请求体包含 `batch_id`、`idempotency_key`、`expected_revision`、`rule_version`、`window_start_ms`、`window_end_ms`、`batch_size` 与 `records` 数组。
- 若 `idempotency_key` 命中历史相同载荷，返回 `200` 且 `deduplicated = true` 不推进修订号；
- 若 `expected_revision` 与当前活跃修订号不一致，返回 `409 Conflict`；
- 若提交成功，返回对账摘要、更新后权重、补加裁决与最新修订号。

### `POST /api/v1/aramid/policies/rollback`
请求体包含 `target_revision`、`reason` 与可选 `retract_batch_ids`。原子回滚规则版本并冻结依赖旧版本的历史提交批次与检查点。

### `GET /api/v1/aramid/audit`
返回按序列逆序排列的审计流水、批次状态与被隔离纺位记录。
