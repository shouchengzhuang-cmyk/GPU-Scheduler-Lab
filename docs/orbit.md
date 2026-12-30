# ORBIT 多策略实验

GPU Scheduler Lab 0.5.0 可独立运行。配套 Mini 0.9.0、Observatory 0.5.0。单次 CLI 进程读取一个有界输入、逐轮输出 JSON 进度，成功后原子写入完整结果。工作台在上层管理排队、限时、取消、历史和重试。Lab 无需 Mini 的代码、凭据或数据库。

## 独立复验

在仓库运行 `uv sync --locked --extra dev`。从 wheel 安装的环境可以直接用 `python` 替代下面的 `uv run --locked python`。将以下内容以 UTF-8 保存为 `request.json`。

```json
{
  "source": "synthetic",
  "policies": ["fifo", "binpack", "spread", "topology"],
  "seeds": [42, 43, 44],
  "params": {"jobs": 96, "nodes": 8, "gpus_per_node": 4, "tenants": 4, "profile": "mixed"}
}
```

```bash
uv run --locked python -m gpu_scheduler_lab.orbit --catalog
uv run --locked python -m gpu_scheduler_lab.orbit --input request.json --output result.json
uv run --locked python -m gpu_scheduler_lab.orbit --validate-snapshot tests/fixtures/mini_ai_cloud/v3-golden.json
```

用不同的输出文件保留各次实验。退出码 0 表示完成，2 表示请求无效，1 表示运行或文件错误。异常时检查最后一行 `error.code` 和 `error.message`。取消时终止本次进程并舍弃无完整产物的运行。避免将旧输出当作本次结果，消费端还要验证输入摘要和所有轮次。

## 选择输入

| source | 输入及策略 |
| --- | --- |
| `snapshot` | `snapshot` 是 Mini 原始导出对象。v1/v2 使用旧导入器与原生策略，仅研究。v3 使用 `mini-spread` / `mini-binpack`，不得与同名原生算法混用。|
| `synthetic` | 参数含作业数、节点数、单节点卡数、租户数、负载、拓扑及可选 `fault_node`、`fault_at`、`recover_at`。节点从 `node-000` 开始。|
| `scenario` | `scenario` 是目录中的标识，例如 `backfill`、`multi-tenant-borrow-reclaim`、`elastic-gang`、`revocable-fleet`。策略只从对应目录项选择。|
| `trace` | `trace` 是合法取得的投影，字段为 `id`、`arrival_time`、`duration_seconds`、`gpu_count`。工作台使用 Mini 内附 Alibaba PAI 样本，保留出处。未完成全量公开集群轨迹验证。|

[请求契约](../contracts/orbit-request-v1.schema.json) · [Mini 快照](../contracts/mini-ai-cloud-v3.schema.json) · [结果契约](../contracts/result-handoff-v2.schema.json)。实际范围还受 `--catalog` 的限制和语义检查约束。相同种子下各策略使用同一份场景，`jitter` 为可选的时长扰动比例，上限 0.5。不同种子可能生成相同的静态场景。比较时按场景摘要去重，每轮仍须通过硬约束。

## 读懂结果

ORBIT 合成作业使用固定种子的随机序列。到达间隔与对数正态时长所需的对数、指数用标准库 Decimal 计算至 50 位有效数字后转换为双精度，避免不同操作系统数学库末位差异改变场景摘要。仿真与摘要使用同一组数据，输入快照、历史轨迹和独立研究基准仍按原方式处理。

`gpu-scheduler-lab.result/v2` 的 `manifest` 记录版本、输入与快照摘要、来源、种子和策略。`results` 每个策略和种子一项，含场景摘要、提交与完成数、指标、任务、租户、资源占用和事件。等待统计到首次开始，完成时间含恢复开销。未完成任务单列，不得只根据成功任务的低等待推荐策略。缺失、不适用的度量保留空值。任何结果的证据级别均为 `SIMULATED`。

Mini v3 以一致快照为起点。已运行任务保留预留且不重复入队，没有可靠释放时间时不假定它们会完成。已排队任务从零点就绪，按 `queued_at` 至采集时间的等待加仿真时钟计算老化，优先级封顶 100，然后比较队序和标识。缺少老化参数或时间使用固定优先级。仿真等待从相对到达算。单步放置映射不保证重现配额、抢占、并发竞争、运行时开销或物理性能。

`gpu_scheduler_lab/orbit/placement.py` 是独立单步放置实现。`batch.py` 维护离散时钟和预留。`native.py`、`timeline.py` 复用原生引擎。`results.py` 计算指标。Mini-Observatory 的独立差分用例按节点、设备列表和拒绝原因逐项对拍。仓库内执行 `uv run --locked --extra dev pytest tests/test_orbit_batch.py tests/test_orbit_experiment.py` 可验证原生和跨版本路径。
