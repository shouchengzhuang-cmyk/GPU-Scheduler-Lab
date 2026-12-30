# GPU-Scheduler-Lab · 从问题找到代码

在本仓库根目录运行下面的测试。先猜一台机器空四卡、一台空两卡、一台全占时，连续到达的双卡和四卡任务会落在哪里。同机限制适用于本例。此处调用真实仿真函数，模拟时钟可以快进，不接触硬件。

~~~sh
uv sync --locked --python 3.12 --extra dev
uv run --locked --extra dev pytest tests/test_lucid_placement.py tests/test_orbit_batch.py
~~~

在 test_lucid_placement.py 设置断点，观察第一次 rank 前后输入不变，再进 run_batch 看第二次尝试何时可行。两个引擎的事件循环各自独立。参照 [ORBIT 输入与输出](orbit.md)。

## 时钟为什么可以跳

[`Simulator.run`](../gpu_scheduler_lab/simulator/engine.py) → [`Simulator._schedule`](../gpu_scheduler_lab/simulator/engine.py) → [`Simulator._dispatch_pending`](../gpu_scheduler_lab/simulator/engine.py)

原生引擎复制场景，把到达与集群事件入堆。按跳过区间的旧状态累计卡秒，再处理同刻事件并尝试调度。队列、租户、分配和具体放置各有角色。

先归还再累计会漏掉刚刚结束的占用。原生拓扑若允许可跨机，单 Worker 结论不能照搬。

案例 B · 对照 [`test_completion_precedes_arrival_at_same_time`](../tests/test_simulator.py)。在文件内搜索链接文字，先读输入和最后一条断言。

## 同一张快照如何公平重放

[`run_experiment`](../gpu_scheduler_lab/orbit/__init__.py) → [`prepare`](../gpu_scheduler_lab/orbit/sources.py) → [`validate_snapshot`](../gpu_scheduler_lab/orbit/snapshots.py) → [`run_batch`](../gpu_scheduler_lab/orbit/batch.py)

读取 v3 请求，校验来源与摘要。每策略各用一份资源副本，只把符合范围的排队任务纳入。按优先级老化、序号和标识处理，结束时核对背景占用恢复。

初始预留不随仿真释放。Kubernetes 加速器准入另计 excluded。历史等待可影响优先级，仿真等待只从模拟到达算起。

案例 C · 对照 [`test_project_batch_uses_queue_order_and_whole_worker_allocations`](../tests/test_orbit_batch.py)。在文件内搜索链接文字，先读输入和最后一条断言。

## 两次纯计算不能代替连续放置

[`rank`](../gpu_scheduler_lab/orbit/placement.py) → [`_evaluate`](../gpu_scheduler_lab/orbit/placement.py) → [`_reserve`](../gpu_scheduler_lab/orbit/batch.py)

rank 返回单机落点、设备与拒因，以及获胜键，没有修改 Worker。批引擎才负责扣账，完成事件再归还。初始空 4、2、0，先 2 后 4，首份用 3 秒。

若两次都对初始快照调用 rank，第二份又看见四张空卡。比较 Spread 等 3 秒、Binpack 等 0 秒。合成样本仍属研究用途。

案例 C · 对照 [`test_keep_one_worker_whole`](../tests/test_lucid_placement.py)。在文件内搜索链接文字，先读输入和最后一条断言。

## 空卡多为什么还落选

[`nvidia_devices`](../gpu_scheduler_lab/orbit/placement.py) → [`rank`](../gpu_scheduler_lab/orbit/placement.py)

只申请 1 卡，A 预留内存 7168，放后占满 8192。B 放后卡占比 3/4。Spread 先比主导占比，选择 B。

改成只比较空闲卡就会选 A。把主机内存放回原值再预测结果。

案例 C · 对照 [`test_more_free_cards_can_lose_under_spread`](../tests/test_lucid_placement.py)。在文件内搜索链接文字，先读输入和最后一条断言。

## 指标先找分母

[`summarize`](../gpu_scheduler_lab/orbit/results.py) → [`_tenant_summary`](../gpu_scheduler_lab/orbit/results.py)

汇总完成数、等待、JCT 与租户质量。等待看首次启动，完成时间看最终结束，读延迟前核对提交量与完成量。

没做完的任务不在完成者的平均等待里。单租户即使显示公平度 1 也不能说明多租户公平。

案例 I · 对照 [`test_jains_fairness_index`](../tests/test_metrics.py)。在文件内搜索链接文字，先读输入和最后一条断言。
