import torch


def build_optimizer(model, lr):
    """各架构使用相同的标准 Adam 配置，方便控制训练变量。"""
    return torch.optim.Adam(
        model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0,
    )
