# DataLoader Worker 重启恢复验证器

本项目用 Python 标准库实现一个确定性的 DataLoader worker 崩溃/重启恢复模型，
根据 `epoch`、`worker_id`、样本索引、prefetch 状态、已确认批次和 epoch
checkpoint，计算重启后需要去重、回填和重放的样本，并给出每个 worker shard
的恢复位置。

## 为什么需要这个工具

场景包含两类容易混淆的状态：

- `w0` 的 worker 进程崩溃后重新拉起。崩溃前停留在 prefetch/输出队列中且未收到
  trainer 确认的样本 `[4, 6]` 被新 generation 再次返回，形成重复投递。
- 健康 worker `w1` 已确认处理批次 `e3-w1-b1`（样本 `[5, 7]`），但该进度没有
  写入 epoch checkpoint。仅按旧 checkpoint 恢复会把这两个样本当成未处理样本。

示例的正确对账结果是：

- 重复样本：`[4, 6]`，均属于 `w0`，观察到 generation `1 -> 2`。
- checkpoint 遗漏样本：`[5, 7]`，属于 `w1`，来自已确认批次 `e3-w1-b1`。
- 崩溃 worker 重放样本：`[4, 6]`。
- 恢复位置：
  - `w0`：shard offset `2`，下一个样本索引 `4`，重放 `[4, 6]`；重放确认后目标
    offset 为 `4`，后续待调度样本为 `[8, 10]`。
  - `w1`：checkpoint offset 为 `2`，但已确认 offset 为 `4`；回填 `[5, 7]` 后
    恢复 offset 为 `4`，下一个样本索引 `9`，在途批次为 `[9, 11]`。

## 不读取真实数据集

项目不包含、不下载、也不打开任何真实数据集文件。示例数据是内存中的整数索引
`0..11`，按 worker rank 取模切分：

- `w0`：`[0, 2, 4, 6, 8, 10]`
- `w1`：`[1, 3, 5, 7, 9, 11]`

Pin memory 也使用 `PinnedMemoryRegistry` 建模 logical pinned buffer 的归属、
generation、释放和重建；不需要安装 PyTorch，也不会分配 CUDA 或真实 pinned
内存。若接入真实 PyTorch DataLoader，可把运行时观察到的 worker generation、
prefetch 条目、ack 批次和 checkpoint 转换成 `RecoverySnapshot` 后调用同一规划器。

## 环境与运行

目标语法兼容 Python 3.8.2；开发验证环境为当前容器 Python 3.14，代码只使用标准库。

运行中文文本报告：

```bash
python -m dataloader_recovery
```

输出 JSON：

```bash
python -m dataloader_recovery --json
```

同时把对账后的 epoch checkpoint 写成 JSON：

```bash
python -m dataloader_recovery --checkpoint-output /tmp/recovered-epoch-3.json
```

模拟 `pin_memory=False`：

```bash
python -m dataloader_recovery --no-pin
```

运行全部 unittest：

```bash
python -m unittest
```

也可以显式运行测试模块：

```bash
python -m unittest tests.test_recovery -v
```

## 代码结构

- `dataloader_recovery/model.py`：worker、prefetch、batch、checkpoint、恢复计划等
  数据模型和快照校验。
- `dataloader_recovery/planner.py`：重复识别、checkpoint 缺口检测、重放项生成和
  shard 恢复游标计算。
- `dataloader_recovery/pin_memory.py`：pinned buffer 注册表、死亡 generation 释放和
  重启后重建。
- `dataloader_recovery/checkpoint.py`：JSON checkpoint 原子读写与回填。
- `dataloader_recovery/scenario.py`：确定性的 worker 失败 + checkpoint 遗漏场景。
- `dataloader_recovery/report.py`：中文报告格式化。
- `dataloader_recovery/cli.py` / `__main__.py`：命令行入口。
- `tests/test_recovery.py`：worker 失败、重复投递、pin memory、checkpoint 恢复和
  CLI 的 unittest。

## 核心 API

```python
from dataloader_recovery import (
    RecoveryPlanner,
    build_incident_scenario,
    apply_checkpoint_backfill,
    JsonCheckpointStore,
)

scenario = build_incident_scenario()
planner = RecoveryPlanner()
outcome = planner.recover(scenario.snapshot, scenario.registry)
plan = outcome.plan

print(plan.duplicate_sample_indices)       # [4, 6]
print(plan.missing_checkpoint_indices)    # [5, 7]
print(plan.replay_sample_indices)         # [4, 6]
print(plan.recoverable_sample_indices)    # [4, 5, 6, 7]
print(plan.positions["w0"].resume_shard_offset)  # 2

reconciled = apply_checkpoint_backfill(scenario.snapshot.checkpoint, plan)
JsonCheckpointStore("checkpoint.json").save(reconciled)
```

## 恢复判定规则

1. 按 `(epoch, worker_id, sample_index)` 聚合所有 prefetch/batch 投递观察；同一
   样本在死亡 worker generation 和重启 generation 中出现时标记为重复。
2. 已确认批次中的样本若不在 epoch checkpoint 的批次或样本集合中，记入
   `checkpoint_gaps`，并生成 checkpoint 回填，而不是盲目重跑。
3. 死亡 generation 中未确认的 prefetch/批次样本生成 `ReplayItem`，由新 worker
   generation 按 shard offset 重放一次；重复投递使用 epoch/worker/sample 幂等键去重。
4. 恢复游标取已 durable checkpoint 与已确认前缀的安全位置；崩溃 worker 遇到未确认
   重放区间时不越过该区间。健康 worker 的已确认但未持久化进度可通过回填推进游标。
5. 崩溃 worker 旧 generation 的 pinned buffer 全部标记失效；重放样本分配新
   generation 的 pinned buffer。`pin_memory=False` 时整条 pin 处理路径为空。

## 测试覆盖

`python -m unittest` 当前运行 13 个用例，覆盖：

- 规范事故中的重复样本、checkpoint 遗漏、重放列表和恢复位置。
- worker 崩溃后尚未产生重复投递时的重放计划，以及重启后再次返回的重复检测。
- 旧 pin buffer 失效、新 generation pin buffer 重建和禁用 pin memory。
- checkpoint 回填、临时 JSON 保存/加载、加载后重新规划不再报告遗漏。
- checkpoint 文件缺失和 epoch 不匹配警告。
- 文本/JSON CLI 与 checkpoint 输出。
