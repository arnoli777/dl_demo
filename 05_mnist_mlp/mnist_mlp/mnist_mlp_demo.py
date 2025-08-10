import logging
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 设置日志格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MLP(nn.Module):
    """
    Multi-Layer Perceptron for MNIST classification.
    Args:
        input_dim (int): Input feature dimension.
        hidden_dim (int): Hidden layer dimension.
        output_dim (int): Output dimension (number of classes).
    Returns:
        None
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super(MLP, self).__init__()
        # 定义三层全连接网络
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the MLP.
        Args:
            x (torch.Tensor): Input tensor.
        Returns:
            torch.Tensor: Output logits.
        """
        # 前向传播，激活函数使用ReLU
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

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
        # 数据搬到设备上
        data, target = data.to(device), target.to(device)
        data = data.view(data.size(0), -1)  # 展平成一维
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
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            data = data.view(data.size(0), -1)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    test_loss /= len(test_loader)
    accuracy = 100. * correct / len(test_loader.dataset)
    logging.info(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n')
    return accuracy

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

def main():
    """
    Main function to run the MLP MNIST demo.
    Args:
        None
    Returns:
        None
    """
    # 设置参数
    batch_size = 64
    epochs = 10
    lr = 0.001
    hidden_dim = 256
    save_dir = './results'
    os.makedirs(save_dir, exist_ok=True)

    # 选择设备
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
    model = MLP(28*28, hidden_dim, 10).to(device)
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
    logging.info('Training and evaluation finished. Plots saved.')

if __name__ == '__main__':
    main()
