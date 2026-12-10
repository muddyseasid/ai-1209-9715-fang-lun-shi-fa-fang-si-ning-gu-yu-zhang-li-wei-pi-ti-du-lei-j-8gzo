# 系统架构设计 (`DESIGN`)

## 1. 模块分层与单向依赖拓扑

项目采用 `src/aramid_bath_align/` 下的 8 个独立领域子包构建单向有向无环图，各子包通过 `contracts.py` 与 `service.py` 暴露稳定接口：

```text
aramid_rule_wal        coag_batch_ingest
       │                      │
       ├──────────┬───────────┤
       ▼          ▼           ▼
       │     tow_pad_masker   │
       │          │           │
       ▼          ▼           │
       └──► bath_decimal_red  │
                  │           │
                  ▼           │
            draft_grad_accum  │
                  │           │
                  ▼           │
           filament_break_gate│
                  │           │
                  ▼           ▼
              tow_reconcile_aud ◄── aramid_shadow_trial
                      │
                      ▼
               coag_fuzz_runner
```

`aramid_shadow_trial` 是批次入口的旁路：它只消费 `aramid_rule_wal` 的候选规则/证据持久化以及已有的切片、掩码、Decimal 归约与门控结果，不参与正式权重与补加裁决。

## 2. 跨模块状态与规则版本传播

1. **`aramid_rule_wal`（持久层账本）**：使用 SQLite WAL 模式持久化凝固浴温敏缩放参数、学习率与裁剪阈值、模型检查点快照、幂等提交键以及审计记录。所有写入均通过 `BEGIN IMMEDIATE` 事务保证乐观锁修订号校验。另含 `trial_candidates` / `trial_evidence` / `trial_outcomes` 三张表，用于影子候选及其证据。
2. **版本快照向下传播**：`tow_pad_masker` 读取活跃规则版本的温敏与牵伸缩放系数生成对齐特征；`bath_decimal_red` 按规范键顺序执行高精 `Decimal` 归约并记录快照版本号；`draft_grad_accum` 在同版本快照下执行梯度累积、L2 范数裁剪与步进衰减调度。
3. **仲裁与回滚隔离**：`filament_break_gate` 校验提交批次绑定的规则版本与基准修订号；当发生规则版本回滚或迟到异常批次撤回时，`tow_reconcile_aud` 与 `aramid_rule_wal` 协同将旧版本衍生的未决批次标记为冻结状态，阻断陈旧累积态污染新版本参数。
4. **影子试算旁路**：`tow_reconcile_aud.process_batch` 在正式提交成功后调用 `aramid_shadow_trial.ShadowTrialEvaluator`，复用同一 `IngestedBatch` 的切片布局，仅以候选规则重新缩放特征并做一次精确归约，得到候选风险分与补加建议，再累积证据并评估接管门禁。正式 `bath_action` 与权重更新在旁路前后完全不变。门禁满足时，入口在正式提交之后以本批提交后的修订号为乐观锁原语原子接管；失败即回退为旧版活跃。

## 3. 数值稳健性与边界处理

- **大偏移量防抵消**：凝固浴 DMSO 浓度与丝束张力往往带有较高稳态基线，统计模块以首个有效采样为基准做平移转换后再累计二阶偏差，并设定分母下界以防零方差异常。
- **任意切批等价性**：归约模块将各纺位分片按 `(assay_ts_ms, lane_id, sample_id)` 规范排序，在 `Decimal(prec=34)` 精度下累积未归一化的梯度分子与有效权重分母，统一在步进终结阶段执行除法归一化，保证逐条、微批、整批、乱序与分片五态输出一致。
- **离群隔离与长尾保留**：仲裁门控区分严重损坏纺位（同时超出统计离群阈值与物理残差上限，执行隔离）与合法高张力长尾工况（执行有界降权保留），避免误杀高牵伸工艺波动信号。
