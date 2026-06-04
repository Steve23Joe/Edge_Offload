import torch
from pandas import read_csv
from torch.utils.data import Dataset


EDGE_FEATURE_COLUMNS = [
    "task_size_mb",
    "task_cpu_cycles",
    "local_bandwidth",
    "edge_bandwidth",
    "edge_cpu_usage",
    "edge_ram_available_gb",
    "distance_km",
    "transmission_delay_ms",
    "local_exec_time_ms",
    "edge_exec_time_ms",
]


class EdgeDataset(Dataset):
    """CSV dataset for binary edge task offloading decisions."""

    def __init__(self, csv_path: str):
        df = read_csv(csv_path)
        self.features = df[EDGE_FEATURE_COLUMNS].values
        self.labels = df["offload_decision"].values

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y
