# Edge RL Offload

该项目用于训练边缘计算任务卸载决策模型。原始单文件脚本已经拆分为包结构，便于维护数据读取、模型定义、分布式初始化和训练入口。

## 目录结构

```text
.
├── edge_rl_offload.py              # 兼容旧用法的启动入口
├── edge_offload/
│   ├── data/
│   │   └── dataset.py              # CSV 数据集与特征列定义
│   ├── distributed/
│   │   └── ddp.py                  # HCCL/NPU 分布式初始化
│   ├── models/
│   │   └── dueling_dqn.py          # Dueling DQN 网络结构
│   └── training/
│       └── train.py                # 参数解析与训练循环
└── README.md
```

## 数据格式

默认读取 `edge_offload_dataset_100m.csv`，需要包含以下特征列：

```text
task_size_mb, task_cpu_cycles, local_bandwidth, edge_bandwidth,
edge_cpu_usage, edge_ram_available_gb, distance_km, transmission_delay_ms,
local_exec_time_ms, edge_exec_time_ms
```

标签列为：

```text
offload_decision
```

## 运行方式

在 Ascend NPU 环境中使用 `torchrun` 启动分布式训练：

```powershell
torchrun --nproc_per_node=8 edge_rl_offload.py --data edge_offload_dataset_100m.csv
```

也可以直接运行新的训练模块：

```powershell
torchrun --nproc_per_node=8 -m edge_offload.training.train --data edge_offload_dataset_100m.csv
```

常用参数：

```text
--data          训练 CSV 路径，默认 edge_offload_dataset_100m.csv
--epochs        训练轮数，默认 50
--batch-size    每个进程的 batch size，默认 2048
--lr            初始学习率，默认 1e-3
--num-workers   DataLoader worker 数量，默认 0
```

## 依赖

需要安装并正确配置：

```text
torch
torch_npu
pandas
```

分布式训练依赖环境变量 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`，通常由 `torchrun` 自动设置。
