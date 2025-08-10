import logging
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 设置日志格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class AutoEncoder(nn.Module):
    """
    Simple convolutional autoencoder for image reconstruction.
    Args:
        None
    Returns:
        None
    """
    def __init__(self):
        super(AutoEncoder, self).__init__()
        # MNIST: 输入1x28x28
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # 16x14x14
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # 32x7x7
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 64x4x4
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), # 32x7x7
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), # 16x14x14
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),  # 1x28x28
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the autoencoder.
        Args:
            x (torch.Tensor): Input tensor.
        Returns:
            torch.Tensor: Reconstructed tensor.
        """
        # 前向传播
        x = self.encoder(x)
        x = self.decoder(x)
        return x

def plot_and_save_loss(train_losses: list, save_dir: str) -> None:
    """
    Plot and save training loss curve.
    Args:
        train_losses (list): Training losses per epoch.
        save_dir (str): Directory to save images.
    Returns:
        None
    """
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Loss Curve')
    plt.savefig(os.path.join(save_dir, 'train_loss.png'))
    plt.close()

def save_reconstructed_images(model: nn.Module, device: torch.device, data_loader: DataLoader, save_dir: str, epoch: int) -> None:
    """
    Save original and reconstructed images for visualization.
    Args:
        model (nn.Module): Trained autoencoder.
        device (torch.device): Device to use.
        data_loader (DataLoader): Data loader.
        save_dir (str): Directory to save images.
        epoch (int): Current epoch.
    Returns:
        None
    """
    model.eval()
    with torch.no_grad():
        for i, (data, _) in enumerate(data_loader):
            data = data.to(device)
            output = model(data)
            if i == 0:
                # MNIST单通道灰度
                fig, axes = plt.subplots(2, 8, figsize=(16, 4))
                for j in range(8):
                    axes[0, j].imshow(data[j].cpu().numpy().squeeze(), cmap='gray')
                    axes[0, j].axis('off')
                    axes[1, j].imshow(output[j].cpu().numpy().squeeze(), cmap='gray')
                    axes[1, j].axis('off')
                plt.savefig(os.path.join(save_dir, f'reconstruction_epoch{epoch}.png'))
                plt.close()
                break

def download_and_prepare_data(data_dir: str) -> tuple:
    """
    Download and prepare MNIST dataset for autoencoder.
    Args:
        data_dir (str): Directory to store data.
    Returns:
        tuple: (train_dataset, test_dataset)
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    return train_dataset, test_dataset

def train(model: nn.Module, device: torch.device, train_loader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module, epoch: int) -> float:
    """
    Train the autoencoder for one epoch.
    Args:
        model (nn.Module): The model to train.
        device (torch.device): Device to use.
        train_loader (DataLoader): Training data loader.
        optimizer (optim.Optimizer): Optimizer.
        criterion (nn.Module): Loss function.
        epoch (int): Current epoch.
    Returns:
        float: Average training loss.
    """
    model.train()
    running_loss = 0.0
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, data)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if batch_idx % 10 == 0:
            logging.info(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.6f}')
    avg_loss = running_loss / len(train_loader)
    return avg_loss

def main():
    """
    Main function to run the Cat vs Dog Autoencoder demo.
    Args:
        None
    Returns:
        None
    """
    batch_size = 16
    epochs = 10
    lr = 0.001
    save_dir = './results'
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device: {device}')

    # 下载和准备数据，数据集保存在当前demo目录下的data文件夹
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    train_dataset, test_dataset = download_and_prepare_data(data_dir)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 初始化模型、损失函数和优化器
    model = AutoEncoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    for epoch in range(1, epochs + 1):
        train_loss = train(model, device, train_loader, optimizer, criterion, epoch)
        train_losses.append(train_loss)
        save_reconstructed_images(model, device, test_loader, save_dir, epoch)

    # 绘制并保存曲线
    plot_and_save_loss(train_losses, save_dir)
    logging.info('Training and reconstruction finished. Plots and images saved.')

if __name__ == '__main__':
    main()
