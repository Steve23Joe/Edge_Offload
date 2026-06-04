import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, DistributedSampler

from edge_offload.data import EdgeDataset
from edge_offload.distributed import setup_ddp
from edge_offload.models import DuelingDQN


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Dueling DQN edge offloading model.")
    parser.add_argument("--data", default="edge_offload_dataset_100m.csv", help="Training CSV path.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=2048, help="Per-process batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    return parser.parse_args()


def train(args):
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"npu:{local_rank}")

    if rank == 0:
        print("边缘计算卸载模型训练启动: Dueling DQN")
        print(f"分布式训练进程数: {world_size}")
        print(f"NPU 数量: {torch.npu.device_count()}")

    dataset = EdgeDataset(args.data)
    sampler = DistributedSampler(dataset)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
    )

    model = DuelingDQN().to(device)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for data, label in loader:
            data, label = data.to(device), label.to(device)
            optimizer.zero_grad()
            out = model(data)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = out.argmax(1)
            correct += (pred == label).sum().item()
            total += label.size(0)

        scheduler.step()

        if rank == 0:
            acc = 100.0 * correct / total if total else 0.0
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch + 1:2d} | Loss: {total_loss:.4f} | "
                f"Acc: {acc:.2f}% | LR: {current_lr:.6f}"
            )

    if rank == 0:
        print("\n边缘计算卸载模型训练完成")
        print("模型: Dueling DQN")
        print(f"训练: {world_size} 进程分布式训练")
        print("场景: 边缘计算任务智能卸载")


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
