> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Aramid Bath Align (`aramid_bath_align`)

芳纶湿法纺丝凝固浴浓度与丝束牵伸张力微批梯度累积与数值对齐服务。纯 Python 3.11 标准库实现，提供凝固浴张力批次接入、传感异常隔离与填充掩码对齐、高精度 `Decimal` 归约、断丝风险梯度累积、浴液补加与纺位隔离裁决、SQLite WAL 规则版本账本以及五态等价验证与线性性能基准。

## 运行环境

- Python 3.11+（仅依赖标准库：`sqlite3`、`decimal`、`math`、`http.server`、`dataclasses`、`tracemalloc`、`argparse`）
- 无第三方运行时依赖

## 快速命令

```bash
# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行主链路诊断演示
PYTHONPATH=src python3 -m aramid_bath_align.cli demo

# 运行线性时延与内存基准
PYTHONPATH=src python3 -m aramid_bath_align.cli bench --items 1500 --batch-size 50

# 运行五态数值等价与异常回放校验
PYTHONPATH=src python3 -m aramid_bath_align.cli fault-replay

# 启动 HTTP 诊断服务
PYTHONPATH=src python3 -m aramid_bath_align.cli serve --host 0.0.0.0 --port 8000
```

## HTTP 接口

- `GET /healthz`：服务健康检查与当前活跃规则版本
- `GET /routes`：已注册路由清单
- `GET /api/v1/aramid/state`：查询当前规则版本、修订号、风险权重与隔离纺位状态
- `POST /api/v1/aramid/batches`：提交凝固浴张力批次并执行对齐累积、风险裁决与审计提交
- `POST /api/v1/aramid/policies/rollback`：回滚规则版本至指定修订号并冻结旧版本滞留批次
- `GET /api/v1/aramid/audit`：查询对账审计流水与批次冻结状态
- `POST /api/v1/aramid/trials`：安装（或覆盖）批次入口影子试算候选规则（不改变活跃规则）
- `GET /api/v1/aramid/trials`：查询候选规则、累计证据与最近一次试算结果
- `POST /api/v1/aramid/trials/takeover`：在证据达门禁时原子接管候选规则；失败保留旧版

## 新规则批次入口试算

候选规则以影子模式在批次入口试跑：正式权重更新与补加裁决始终走旧版规则，影子结果只作为 `shadow_bath_action` / `shadow_risk_score` 建议对外展示。系统按证据（批次数、少见工况见证数、风险下降、误报下降）判断何时接管；接管以乐观锁修订号原子发布，失败即回退旧版。1000 条读数的试算峰值内存与耗时均受测试约束不超过现网基线四倍。详见 [docs/SPEC.md](docs/SPEC.md) 第 4 节。
