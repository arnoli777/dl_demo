import logging
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.datasets.utils import download_url
from torchvision.io import read_image
from torchvision.utils import make_grid
from PIL import Image

# 设置日志格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SimpleCNN(nn.Module):
    """
    Simple CNN for Cat vs Dog classification.
    Args:
        None
    Returns:
        None
    """
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 更深更宽的卷积网络
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 16 * 16, 256)
        self.fc2 = nn.Linear(256, 2)

    def forward(self, x: torch.Tensor, save_feature: bool = False, feature_path: str = None) -> torch.Tensor:
        """
        Forward pass of the CNN.
        Args:
            x (torch.Tensor): Input tensor.
            save_feature (bool): Whether to save feature vector after conv layers.
            feature_path (str): Path to save feature vector.
        Returns:
            torch.Tensor: Output logits.
        """
        # 三层卷积+BN+ReLU+池化
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        feature = x.view(x.size(0), -1)
        if save_feature and feature_path is not None:
            np.savetxt(feature_path, feature.detach().cpu().numpy(), fmt='%.6f')
            logging.info(f'Feature vector saved to {feature_path}')
        x = torch.relu(self.fc1(feature))
        x = self.fc2(x)
        return x

def plot_and_save(train_losses: list, test_accuracies: list, save_dir: str) -> None:
    """
    Plot and save training loss and test accuracy curves.
    Args:
        train_losses (list): Training losses per epoch.
        test_accuracies (list): Test accuracies per epoch.
        save_dir (str): Directory to save images.
    Returns:
        None
    """
    # 绘制损失和准确率曲线
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Loss Curve')
    plt.savefig(os.path.join(save_dir, 'train_loss.png'))
    plt.close()

    plt.figure()
    plt.plot(test_accuracies, label='Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Test Accuracy Curve')
    plt.savefig(os.path.join(save_dir, 'test_accuracy.png'))
    plt.close()

def train(model: nn.Module, device: torch.device, train_loader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module, epoch: int) -> float:
    """
    Train the model for one epoch.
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
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if batch_idx % 10 == 0:
            logging.info(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.6f}')
    avg_loss = running_loss / len(train_loader)
    return avg_loss

def test(model: nn.Module, device: torch.device, test_loader: DataLoader, criterion: nn.Module, save_feature: bool = False, feature_dir: str = None) -> float:
    """
    Evaluate the model on the test set.
    Args:
        model (nn.Module): The model to evaluate.
        device (torch.device): Device to use.
        test_loader (DataLoader): Test data loader.
        criterion (nn.Module): Loss function.
        save_feature (bool): Whether to save feature vectors.
        feature_dir (str): Directory to save feature vectors.
    Returns:
        float: Test accuracy.
    """
    model.eval()
    correct = 0
    with torch.no_grad():
        for idx, (data, target) in enumerate(test_loader):
            data, target = data.to(device), target.to(device)
            # 只保存前5个batch的特征向量
            save = save_feature and idx < 5 and feature_dir is not None
            feature_path = os.path.join(feature_dir, f'feature_batch{idx}.txt') if save else None
            output = model(data, save_feature=save, feature_path=feature_path)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    accuracy = 100. * correct / len(test_loader.dataset)
    logging.info(f'Test set: Accuracy: {accuracy:.2f}%')
    return accuracy

def prepare_data_from_local(data_dir: str) -> tuple:
    """
    Prepare a small cat vs dog dataset from local images.
    Args:
        data_dir (str): Directory containing 'small/Cat' and 'small/Dog' folders.
    Returns:
        tuple: (train_dataset, test_dataset)
    """
    from torchvision.datasets import ImageFolder
    train_dir = os.path.join(data_dir, 'dogs-vs-cats', 'train')
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
    ])
    dataset = ImageFolder(train_dir, transform=transform)
    n = len(dataset)
    indices = list(range(n))
    split = int(0.8 * n)
    train_idx, test_idx = indices[:split], indices[split:]
    train_dataset = torch.utils.data.Subset(dataset, train_idx)
    test_dataset = torch.utils.data.Subset(dataset, test_idx)
    return train_dataset, test_dataset

def main():
    """
    Main function to run the Cat vs Dog CNN demo.
    Args:
        None
    Returns:
        None
    """
    batch_size = 32
    epochs = 15
    lr = 0.003
    save_dir = './results'
    feature_dir = './features'
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(feature_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device: {device}')

    # 只处理本地已准备好的数据集，不再下载
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    train_dataset, test_dataset = prepare_data_from_local(data_dir)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 初始化模型、损失函数和优化器
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    test_accuracies = []
    for epoch in range(1, epochs + 1):
        train_loss = train(model, device, train_loader, optimizer, criterion, epoch)
        train_losses.append(train_loss)
        test_acc = test(model, device, test_loader, criterion, save_feature=(epoch==epochs), feature_dir=feature_dir)
        test_accuracies.append(test_acc)

    # 绘制并保存曲线
    plot_and_save(train_losses, test_accuracies, save_dir)
    logging.info('Training and evaluation finished. Plots and features saved.')

if __name__ == '__main__':
    main()
