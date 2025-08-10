import logging
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 设置日志格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SimpleCNN(nn.Module):
    """
    Simple CNN for MNIST digit classification.
    Args:
        None
    Returns:
        None
    """
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 两层卷积+池化+全连接
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor, return_feature: bool = False) -> torch.Tensor:
        """
        Forward pass of the CNN.
        Args:
            x (torch.Tensor): Input tensor.
        return_feature (bool): If True, also return the feature vector after conv layers.
        Returns:
            torch.Tensor: Output logits.
            torch.Tensor (optional): Feature vector if return_feature is True.
        """
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        feature = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(feature))
        x = self.fc2(x)
        if return_feature:
            return x, feature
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
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Loss Curve')
    plt.savefig(os.path.join(save_dir, 'cnn_train_loss.png'))
    plt.close()

    plt.figure()
    plt.plot(test_accuracies, label='Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Test Accuracy Curve')
    plt.savefig(os.path.join(save_dir, 'cnn_test_accuracy.png'))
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
        if batch_idx % 100 == 0:
            logging.info(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.6f}')
    avg_loss = running_loss / len(train_loader)
    return avg_loss

def test(model: nn.Module, device: torch.device, test_loader: DataLoader, criterion: nn.Module) -> float:
    """
    Evaluate the model on the test set.
    Args:
        model (nn.Module): The model to evaluate.
        device (torch.device): Device to use.
        test_loader (DataLoader): Test data loader.
        criterion (nn.Module): Loss function.
    Returns:
        float: Test accuracy.
    """
    model.eval()
    correct = 0
    img_idx = 0
    feature_dir = './results/features'
    os.makedirs(feature_dir, exist_ok=True)
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            # 对每一张图片分别保存特征向量
            for i in range(data.size(0)):
                _, feature = model(data[i:i+1], return_feature=True)
                np.savetxt(os.path.join(feature_dir, f'feature_{img_idx}.txt'), feature.cpu().numpy(), fmt='%.6f')
                img_idx += 1
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    accuracy = 100. * correct / len(test_loader.dataset)
    logging.info(f'Test set: Accuracy: {accuracy:.2f}%')
    return accuracy

def main():
    """
    Main function to run the MNIST CNN demo.
    Args:
        None
    Returns:
        None
    """
    batch_size = 64
    epochs = 10
    lr = 0.001
    save_dir = './results'
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device: {device}')

    # 下载并加载数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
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
        test_acc = test(model, device, test_loader, criterion)
        test_accuracies.append(test_acc)

    # 绘制并保存曲线
    plot_and_save(train_losses, test_accuracies, save_dir)
    logging.info('CNN Training and evaluation finished. Plots saved.')

if __name__ == '__main__':
    main()
