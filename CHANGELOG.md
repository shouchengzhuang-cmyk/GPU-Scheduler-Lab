# Changelog

本项目的重要变更记录在此文件中。格式参考 Keep a Changelog，版本遵循 [release policy](docs/release-policy.md) 中的语义化版本规则。

## [Unreleased]

- 新增[离散事件导读](docs/lucid.md)与三节点教学测试，验证连续放置和主机内存改变选择的反例。

## [0.5.0] - 2026-12-30

- 新增 [ORBIT 独立入口](docs/orbit.md)，支持多策略、多种子、进度、结构化错误、可验证的 manifest 和时间线。wheel 内附原生场景。
- 兼容 Mini v1/v2，新增 v3 批队列、设备约束、预留和老化建模。`mini-binpack` 与 `mini-spread` 独立复现 Mini 单步放置，原生策略保留各自语义。
- 对无抢占和回收的调度轮缓存空闲卡数。增加时钟停滞检查，规范不变量基线的文本行尾，保留原始研究输入哈希。

## [0.4.1] - 2026-09-12

### Changed

- Refreshed the canonical simulator evidence bundle after PR #26 defined `waiting_time` uniformly as arrival/submission to first start for fixed and elastic jobs.
- Canonical reports now state that preemption, checkpoint, restart, post-start elastic execution, and later suspension belong to turnaround or overhead metrics rather than queue wait.
- Historical pre-correction p95 wait values are retained only as historical context and are not numerically comparable to the refreshed canonical p95 values under an unchanged definition.

### Security

- This release remains `SIMULATED`; no real NVIDIA GPU, Ascend hardware, CUDA/NCCL, Kubernetes production, or deployment validation is claimed.

## [0.4.0] - 2026-09-03

### Added

- Typed Mini AI Cloud v2 accelerator exchange: explicit NVIDIA GPU and Huawei Ascend NPU constraints, runtime profiles and capabilities.
- Heterogeneous topology/outage simulation coverage, priority-safe cross-vendor reclaim, and contract timestamp regressions.
- Optional bounded parallel study execution with deterministic aggregation and resumable parallel outcomes.

### Changed

- Parallel study work is transplanted from the reviewed #15 series onto the current main baseline; the default remains serial.
- v2 timestamp schema and adapter accept documented UTC-naive values while v1 keeps its frozen compatibility boundary.

### Security

- Typed accelerator exchange remains offline and `SIMULATED`; no real GPU, Kubernetes, production scheduler, or deployment claim is introduced.

## [0.3.0] - 2026-08-26

### Added

- wheel 构建与独立 CLI 安装冒烟门禁。
- 许可证、安全策略、贡献指南、路线图和 GitHub 协作模板。
- 可恢复的 sensitivity/ablation runner、正式 study report、表格、图表与哈希清单。
- 12 条调度不变量合同、语义断言与 deterministic golden baseline。
- Mini AI Cloud v1 输入 JSON Schema、golden compatibility fixture 和 `SIMULATED` 结果 handoff schema。

### Changed

- 包、运行时、CLI、README 与 release checklist 统一为 `0.3.0`。
- README 首屏明确研究问题、模拟边界和项目治理入口。
- v1 adapter 明确过滤 CPU-only Task 与 unhealthy GPU，映射 model/topology，并接受、审计但不解释未知字段。

### Security

- 将开发测试依赖提升到 `pytest>=9.0.3,<10`，避免受 CVE-2025-71176 / GHSA-6w46-j5rx-g56g 影响的旧版本进入发布验证环境。

`0.3.0` 条目是 release 准备事实；尚未自动创建 tag、GitHub Release 或部署。
