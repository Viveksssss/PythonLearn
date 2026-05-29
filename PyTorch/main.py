# import torch
# import torch.nn as nn
# import torch.optim as optim
# import matplotlib.pyplot as plt
# import numpy as np

# # 设置中文显示
# plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'DejaVu Sans']
# plt.rcParams['axes.unicode_minus'] = False

# # 创建数据集
# def create_dataset():
#     # 真实函数: y = 2x + 1
#     np.random.seed(42)
#     x_data = torch.linspace(-3, 3, 100).reshape(-1, 1)
#     y_data = 2 * x_data + 1 + torch.randn(x_data.shape) * 0.5  # 加噪声
#     return x_data, y_data

# x_data, y_data = create_dataset()

# # 定义模型
# class LinearModel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.linear = nn.Linear(1, 1)

#     def forward(self, x):
#         return self.linear(x)

#     def get_params(self):
#         return self.linear.weight.item(), self.linear.bias.item()

# # 训练函数
# def train_model(optimizer_name, lr=0.01, epochs=500):
#     model = LinearModel()
#     criterion = nn.MSELoss()

#     # 选择优化器
#     if optimizer_name == 'SGD':
#         optimizer = optim.SGD(model.parameters(), lr=lr)
#     elif optimizer_name == 'Momentum':
#         optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
#     elif optimizer_name == 'Adam':
#         optimizer = optim.Adam(model.parameters(), lr=lr)
#     elif optimizer_name == 'RMSprop':
#         optimizer = optim.RMSprop(model.parameters(), lr=lr)
#     elif optimizer_name == 'Adagrad':
#         optimizer = optim.Adagrad(model.parameters(), lr=lr)
#     elif optimizer_name == 'AdamW':
#         optimizer = optim.AdamW(model.parameters(), lr=lr)
#     elif optimizer_name == 'Rprop':
#         optimizer = optim.Rprop(model.parameters(), lr=lr)
#     else:
#         raise ValueError(f"Unknown optimizer: {optimizer_name}")

#     losses = []
#     weights = []
#     biases = []

#     for epoch in range(epochs):
#         # 前向传播
#         pred = model(x_data)
#         loss = criterion(pred, y_data)

#         # 反向传播
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         # 记录数据
#         losses.append(loss.item())
#         w, b = model.get_params()
#         weights.append(w)
#         biases.append(b)

#         # if epoch % 100 == 0:
#             # print(f"{optimizer_name} - Epoch {epoch}, Loss: {loss.item():.4f}, w={w:.4f}, b={b:.4f}")

#     return losses, weights, biases, model

# # 训练所有优化器
# optimizers = ['SGD', 'Momentum', 'Adam', 'RMSprop', 'Adagrad', 'AdamW','Rprop']
# results = {}

# print("=" * 60)
# print("开始训练不同优化器")
# print("=" * 60)

# for opt_name in optimizers:
#     print(f"\n训练 {opt_name}...")
#     losses, weights, biases, model = train_model(opt_name, lr=0.1, epochs=500)
#     results[opt_name] = {
#         'losses': losses,
#         'weights': weights,
#         'biases': biases,
#         'model': model
#     }

# # 创建可视化
# fig = plt.figure(figsize=(16, 12))

# # 1. 损失函数对比图
# ax1 = plt.subplot(3, 2, 1)
# for opt_name in optimizers:
#     ax1.plot(results[opt_name]['losses'], label=opt_name, linewidth=2)
# ax1.set_xlabel('Epoch')
# ax1.set_ylabel('Loss')
# ax1.set_title('不同优化器的损失下降曲线对比')
# ax1.set_yscale('log')  # 使用对数坐标
# ax1.legend()
# ax1.grid(True, alpha=0.3)

# # 2. 最终损失对比（柱状图）
# ax2 = plt.subplot(3, 2, 2)
# final_losses = [results[opt]['losses'][-1] for opt in optimizers]
# bars = ax2.bar(optimizers, final_losses, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b','#678cff'])
# ax2.set_xlabel('Optimizer')
# ax2.set_ylabel('Final Loss')
# ax2.set_title('最终损失值对比')
# ax2.set_yscale('log')
# # 在柱状图上显示数值
# for bar, loss in zip(bars, final_losses):
#     height = bar.get_height()
#     ax2.text(bar.get_x() + bar.get_width()/2., height, f'{loss:.4f}', ha='center', va='bottom')

# # 3. 权重收敛过程对比
# ax3 = plt.subplot(3, 2, 3)
# for opt_name in optimizers:
#     ax3.plot(results[opt_name]['weights'], label=opt_name, linewidth=2, alpha=0.8)
# ax3.axhline(y=2.0, color='r', linestyle='--', label='真实权重 (w=2)', linewidth=2)
# ax3.set_xlabel('Epoch')
# ax3.set_ylabel('Weight (w)')
# ax3.set_title('权重收敛过程对比')
# ax3.legend(loc='lower right')
# ax3.grid(True, alpha=0.3)

# # 4. 偏置收敛过程对比
# ax4 = plt.subplot(3, 2, 4)
# for opt_name in optimizers:
#     ax4.plot(results[opt_name]['biases'], label=opt_name, linewidth=2, alpha=0.8)
# ax4.axhline(y=1.0, color='r', linestyle='--', label='真实偏置 (b=1)', linewidth=2)
# ax4.set_xlabel('Epoch')
# ax4.set_ylabel('Bias (b)')
# ax4.set_title('偏置收敛过程对比')
# ax4.legend(loc='lower right')
# ax4.grid(True, alpha=0.3)

# # 5. 最终拟合结果对比
# ax5 = plt.subplot(3, 2, 5)
# # 绘制原始数据点
# ax5.scatter(x_data.numpy(), y_data.numpy(), alpha=0.5, s=10, label='训练数据', color='gray')
# # 绘制真实函数
# x_line = torch.linspace(-3, 3, 100).reshape(-1, 1)
# y_true = 2 * x_line + 1
# ax5.plot(x_line.numpy(), y_true.numpy(), 'r--', label='真实函数: y=2x+1', linewidth=2)
# # 绘制各优化器的拟合结果
# colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b','#678cff']
# for i, opt_name in enumerate(optimizers):
#     model = results[opt_name]['model']
#     with torch.no_grad():
#         y_pred = model(x_line)
#     ax5.plot(x_line.numpy(), y_pred.numpy(), label=opt_name, color=colors[i], linewidth=2, alpha=0.7)
# ax5.set_xlabel('x')
# ax5.set_ylabel('y')
# ax5.set_title('不同优化器的最终拟合效果对比')
# ax5.legend(loc='upper left', fontsize=8)
# ax5.grid(True, alpha=0.3)

# # 6. 收敛速度对比（达到某阈值所需的迭代次数）
# ax6 = plt.subplot(3, 2, 6)
# threshold = 0.3  # 损失阈值
# convergence_epochs = []
# for opt_name in optimizers:
#     losses = results[opt_name]['losses']
#     epochs_to_converge = next((i for i, loss in enumerate(losses) if loss < threshold), len(losses))
#     convergence_epochs.append(epochs_to_converge)

# bars = ax6.bar(optimizers, convergence_epochs, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'])
# ax6.set_xlabel('Optimizer')
# ax6.set_ylabel(f'Epochs to reach Loss < {threshold}')
# ax6.set_title('收敛速度对比（达到阈值所需的迭代次数）')
# for bar, epochs in zip(bars, convergence_epochs):
#     height = bar.get_height()
#     ax6.text(bar.get_x() + bar.get_width()/2., height, f'{epochs}', ha='center', va='bottom')

# plt.tight_layout()
# plt.savefig('optimizer_comparison.png', dpi=150, bbox_inches='tight')
# plt.show()

# # 打印总结报告
# print("\n" + "=" * 60)
# print("优化器对比总结报告")
# print("=" * 60)
# print(f"{'优化器':<12} {'最终损失':<12} {'最终权重(w)':<12} {'最终偏置(b)':<12} {'收敛速度(epochs)':<15}")
# print("-" * 60)
# for opt_name in optimizers:
#     final_loss = results[opt_name]['losses'][-1]
#     final_w = results[opt_name]['weights'][-1]
#     final_b = results[opt_name]['biases'][-1]
#     converge = convergence_epochs[optimizers.index(opt_name)]
#     print(f"{opt_name:<12} {final_loss:<12.6f} {final_w:<12.4f} {final_b:<12.4f} {converge:<15}")
# print("=" * 60)

# # 额外分析：学习率敏感性测试
# print("\n" + "=" * 60)
# print("学习率敏感性测试 (以Adam为例)")
# print("=" * 60)

# lr_test = [0.001, 0.01, 0.1, 1.0]
# plt.figure(figsize=(12, 6))

# for lr in lr_test:
#     losses, _, _, _ = train_model('Adam', lr=lr, epochs=300)
#     plt.plot(losses, label=f'lr={lr}', linewidth=2)

# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.title('Adam优化器在不同学习率下的表现')
# plt.yscale('log')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('learning_rate_test.png', dpi=150, bbox_inches='tight')
# plt.show()


# import torch
# class LogisticLinerModel(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.linear = torch.nn.Linear(8,1)

#     def forward(self,x):
#         y_pred = torch.sigmoid(self.linear(x))
#         return y_pred

# x_data:torch.Tensor = torch.Tensor([[1.0],[2.0],[3.0]])
# y_data:torch.Tensor = torch.Tensor([[0.2],[0.4],[0.6]])


# model = LogisticLinerModel()
# criterion = torch.nn.BCELoss(reduction="sum")
# optimizer = torch.optim.SGD(model.parameters(),lr = 0.01)

# for epoch in range(10000):
#     y_pred = model(x_data)
#     loss = criterion(y_pred,y_data)
#     print(epoch,loss.item())

#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()

# print("loss:",loss.item())
# print("4:",model.forward(torch.Tensor([20.0])).item())


# import matplotlib.pyplot as plt
# import numpy as np
# x = np.linspace(0,10,200)
# x_t = torch.Tensor(x).view((200,1))
# y_t = model(x_t)

# y = y_t.data.numpy()

# plt.plot(x,y)
# plt.plot([0,10],[0.5,0.5],c='r')
# plt.xlabel("Houts")
# plt.ylabel("Probability of Pass")
# plt.grid()
# plt.show()


# import torch
# import numpy as np
# from torch.utils.data import Dataset
# from torch.utils.data import DataLoader


# class DiabetesDataset(Dataset):
#     def __init__(self, filepath, delimeter=","):
#         xy = np.loadtxt(filepath, delimiter=delimeter, dtype=np.float32)
#         self.len = xy.shape[0]
#         self.x_data = torch.from_numpy(xy[:, :-1])
#         self.y_data = torch.from_numpy(xy[:, [-1]])

#     def __getitem__(self, index):
#         return self.x_data[index], self.y_data[index]

#     def __len__(self):
#         return self.len


# dataset = DiabetesDataset("diabetes.csv")
# train_loader = DataLoader(
#     dataset=dataset,
#     batch_size=32,
#     shuffle=True,
#     num_workers=4,
# )


# class LogisticLinerModel(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.linear1 = torch.nn.Linear(8, 4)
#         self.linear2 = torch.nn.Linear(4, 1)
#         self.relu = torch.nn.ReLU()  # 用ReLU不要用Sigmoid
#         self.sigmoid = torch.nn.Sigmoid()

#     def forward(self, x):
#         x = self.relu(self.linear1(x))  # 隐藏层用ReLU
#         x = self.sigmoid(self.linear2(x))  # 输出层用Sigmoid
#         return x


# # 加载数据
# xy = np.loadtxt("diabetes.csv", delimiter=",", dtype=np.float32)
# x_data = torch.from_numpy(xy[:, :-1])
# y_data = torch.from_numpy(xy[:, [-1]])

# # 关键：数据归一化（你的数据范围差异大）
# x_data = (x_data - x_data.mean(dim=0)) / x_data.std(dim=0)

# model = LogisticLinerModel()
# criterion = torch.nn.BCELoss(reduction="mean")  # 用mean不要用sum
# optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # Adam比SGD好

# # 训练
# for epoch in range(100):
#     for i, data in enumerate(train_loader):
#         inputs, labels = data
#         y_pred = model(inputs)
#         loss = criterion(y_pred, labels)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#     print(epoch, i, loss.item())


# print("Final loss:", loss.item())

# # 测试
# test_input = torch.Tensor(
#     [
#         [
#             -0.529412,
#             0.477387,
#             0.213115,
#             -0.494949,
#             -0.307329,
#             0.0402385,
#             -0.737831,
#             -0.7,
#         ],
#         [
#             0.529412,
#             0.266332,
#             0.47541,
#             0,
#             0,
#             0.293592,
#             -0.568745,
#             -0.3,
#         ],
#     ]
# )
# # 测试数据也要归一化
# test_input = (test_input - x_data.mean(dim=0)) / x_data.std(dim=0)

# with torch.no_grad():
#     predictions = model(test_input).numpy()
#     for i, p in enumerate(predictions):
#         print(f"样本{i+1}: 概率={p[0]:.4f}, 结果={'糖尿病' if p[0] > 0.5 else '健康'}")


# import torch

# criterion = torch.nn.CrossEntropyLoss()
# Y = torch.LongTensor([2, 0, 1])

# Y_pred1 = torch.Tensor([[0.1, 0.2, 0.9], [1.1, 0.1, 0.2], [0.2, 2.1, 0.1]])
# Y_pred2 = torch.Tensor([[0.8, 0.2, 0.3], [0.2, 0.3, 0.5], [0.2, 0.2, 0.5]])


# l1 = criterion(Y_pred1, Y)
# l2 = criterion(Y_pred2, Y)
# print("Batch loss1 = ", l1.data, "\nBatch loss2 = ", l2.data)


import torch
from torchvision import transforms
from torchvision import datasets
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim

batch_size = 256
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)


train_dataset = datasets.MNIST(
    root="./dataset/mniset/",
    train=True,
    download=True,
    transform=transform,
)

train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

test_dataset = datasets.MNIST(
    root="./dataset/mniset/",
    train=False,
    download=True,
    transform=transform,
)

test_loader = DataLoader(test_dataset, shuffle=True, batch_size=batch_size)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(784, 512)
        self.l2 = torch.nn.Linear(512, 256)
        self.l3 = torch.nn.Linear(256, 128)
        self.l4 = torch.nn.Linear(128, 64)
        self.l5 = torch.nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        x = F.relu(self.l3(x))
        x = F.relu(self.l4(x))
        return self.l5(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Net().to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)


running_loss = 0.0


def train(epoch):
    running_loss = 0.0
    for batch_idx, data in enumerate(train_loader):
        inputs, target = data
        inputs, target = inputs.to(device), target.to(device)
        outputs = model(inputs)
        optimizer.zero_grad()
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if (batch_idx + 1) % 50 == 0:
            print("[%d,%5d] loss:%.3f" % (epoch + 1, batch_idx + 1, running_loss / 50))
            running_loss = 0.0


def test():
    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)  # ← 加这一行
            outputs = model(images)
            _, predicted = torch.max(outputs.data, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        print("Accuracy on test set:%d %%" % (100 * correct / total))


if "__main__" == __name__:
    for epoch in range(2):
        train(epoch)
        # test()

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(10, 10, figsize=(20, 20))
    axes = axes.flatten()  # 把二维数组展平成一维，方便索引

    for n, (x, xx) in enumerate(test_dataset):
        if n >= 100:
            break
        data = x[0].to(device)
        predict = torch.argmax(model.forward(data))

        axes[n].imshow(x[0])
        if predict != xx:
            axes[n].set_title(str(int(predict)) + ":" + str(int(xx)), color="red")
        else:
            axes[n].set_title(str(int(predict)) + ":" + str(int(xx)), color="black")
        axes[n].axis("off")
    plt.tight_layout()
    plt.subplots_adjust(
        left=0.03, right=0.97, bottom=0.03, top=0.97, hspace=0.5
    )  # 数值越大，行间距越宽

    plt.show()

# import torch

# in_channels, out_channels = 5, 10
# width, height = 100, 100
# kernal_size = 3
# batch_size = 1
# input = torch.randn(batch_size, in_channels, width, height)

# conv_layer = torch.nn.Conv2d(in_channels, out_channels, kernel_size=kernal_size)
# # conv_layer = torch.nn.Conv2d(in_channels, out_channels,padding=1, kernel_size=kernal_size)
# output = conv_layer(input)

# print(input.shape)
# print(output.shape)
# print(conv_layer.weight.shape)


# import torch
# input = [3,4,5,6,7,
#          2,4,6,8,2,
#          1,6,7,8,4,
#          9,7,4,6,2,
#          3,7,5,4,1]
# input = torch.Tensor(input).view(1,1,5,5) # bchw

# conv_layer = torch.nn.Conv2d(1,1,kernel_size=3,stride=2,bias=False)
# kernel = torch.Tensor([1,2,3,4,5,6,7,8,9]).view(1,1,3,3)
# conv_layer.weight.data = kernel.data
# output = conv_layer(input)
# print(output)


# input2 = [3,4,6,5,
#           2,4,6,8,
#           1,6,7,8,
#           9,7,4,6]
# input2 = torch.Tensor(input2).view(1,1,4,4)

# maxpooling_layer = torch.nn.MaxPool2d(kernel_size=2)
# output = maxpooling_layer(input2)
# print(output)


# import torch
# from torchvision import transforms
# from torchvision import datasets
# from torch.utils.data import DataLoader
# import torch.nn.functional as F
# import torch.optim as optim

# batch_size = 256
# transform = transforms.Compose(
#     [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
# )


# train_dataset = datasets.MNIST(
#     root="./dataset/mniset/",
#     train=True,
#     download=True,
#     transform=transform,
# )

# train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

# test_dataset = datasets.MNIST(
#     root="./dataset/mniset/",
#     train=False,
#     download=True,
#     transform=transform,
# )

# test_loader = DataLoader(test_dataset, shuffle=True, batch_size=batch_size)


# class Net(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = torch.nn.Conv2d(1, 10, 5)
#         self.bn1 = torch.nn.BatchNorm2d(10)  # 新增
#         self.conv2 = torch.nn.Conv2d(10, 20, 5)
#         self.bn2 = torch.nn.BatchNorm2d(20)  # 新增
#         self.pooling = torch.nn.MaxPool2d(2)
#         self.fc = torch.nn.Linear(320, 10)
#         self.dropout = torch.nn.Dropout(0.5)

#     def forward(self, x):
#         batch_size = x.size(0)
#         x = self.pooling(torch.nn.functional.relu(self.bn1(self.conv1(x))))  # 改
#         x = self.pooling(torch.nn.functional.relu(self.bn2(self.conv2(x))))  # 改
#         x = x.view(batch_size, -1)

#         # x = self.dropout(x)
#         x = self.fc(x)
#         return x


# model = Net()
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.to(device)
# criterion = torch.nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.01)


# def train(epoch):
#     running_loss = 0.0
#     for batch_idx, data in enumerate(train_loader):
#         inputs, target = data
#         inputs, target = inputs.to(device), target.to(device)

#         optimizer.zero_grad()

#         outputs = model(inputs)
#         loss = criterion(outputs, target)
#         loss.backward()
#         optimizer.step()

#         running_loss += loss.item()
#         if batch_idx % 50 == 0:
#             print(
#                 "[%d,%5d] loss : %.3f" % (epoch + 1, batch_idx + 1, running_loss / 50)
#             )
#             running_loss = 0


# def test():
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for data in test_loader:
#             inputs, target = data
#             inputs, target = inputs.to(device), target.to(device)
#             outputs = model(inputs)
#             _, predicted = torch.max(outputs.data, dim=1)
#             total += target.size(0)
#             correct += (predicted == target).sum().item()

#         print(
#             "Accuracy on test set : %d %% [%d/%d]"
#             % (100 * correct / total, correct, total)
#         )


# if "__main__" == __name__:
#     for epoch in range(10):
#         train(epoch)
#         test()


# import torch
# from torchvision import transforms
# from torchvision import datasets
# from torch.utils.data import DataLoader
# import torch.nn.functional as F
# import torch.optim as optim

# batch_size = 256
# transform = transforms.Compose(
#     [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
# )


# train_dataset = datasets.MNIST(
#     root="./dataset/mniset/",
#     train=True,
#     download=True,
#     transform=transform,
# )

# train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

# test_dataset = datasets.MNIST(
#     root="./dataset/mniset/",
#     train=False,
#     download=True,
#     transform=transform,
# )

# test_loader = DataLoader(test_dataset, shuffle=True, batch_size=batch_size)

"""
口诀一：避免早期“瓶颈”（别在门口就卡住）
    “避免特征表示瓶颈，尤其是在网络的前面。”

    通俗理解：

    瓶颈：指特征图的尺寸被压缩得太厉害。

    例子：一张 28x28 的图片，一上来就把它缩成 4x4。这会丢掉大量细节信息。

    原则：在网络的浅层（靠近输入），不要用太大的步长或池化。应该让特征图的尺寸温和地、逐步地缩小，给网络留出足够空间去观察细节。

口诀二：高维空间更容易“分家”
    “高维信息更适合在网络的局部处理。... 逐步增加非线性激活响应可以解耦合更多的特征。”

    通俗理解：

    低维空间：特征混在一起，很难分开。比如把一个箱子里的红球和蓝球混在一起。

    高维空间：特征更容易被区分开。把箱子变成一个大仓库，每个球都有自己的专属隔间。

    原则：在局部处理（如 3x3 卷积）之前，先用 1x1 卷积把通道数扩大（升维），让特征在高维空间里更容易区分。然后引入 ReLU 等非线性激活，把混在一起的特征“撕开”。

    一句话：先升维，再卷积，有利于特征分离。

口诀三：先“压缩”，再“放大”
    “空间聚合可以通过低维嵌入，不会导致网络表示能力的降低。... 在空间聚合前先对输入信息进行降维处理。”

    通俗理解：

    空间聚合：指 3x3、5x5 这种大卷积，它们会关注周围像素。

    降维：指用 1x1 卷积减少通道数。

    原则：在进行大卷积之前，先用 1x1 卷积把通道数降下来（降维）。这能大幅减少计算量，且不会损失特征表达能力。

    一句话：先降维，再大卷积，省计算不降性能。

口诀四：深度和宽度要“携手并进”
    “平衡好网络的深度和宽度。... 两者并行增加获得的性能提升是最大的。”

    通俗理解：

    深度：网络有多少层（比如 10 层 vs 100 层）。

    宽度：每一层有多少个通道（比如 16 通道 vs 128 通道）。

    原则：不要只加层数，也不要只加通道数。在计算资源固定的情况下，应该同时增加深度和宽度，这样性能提升最明显。

用一个生活化的比喻串联这四条口诀
想象你在开一家工厂（训练网络）：

    口诀一：在原材料进厂的地方（网络浅层），不要把原料一下子压得太碎（避免瓶颈），要分级研磨，保留信息。

    口诀二：在加工车间（局部处理），先把原料分配到更多的架子上（升维到高维），更容易区分不同种类（解耦合特征）。

    口诀三：在进入大型机器（大卷积）前，先对原料进行初步筛选和打包（降维），减少搬运成本（计算量）。

    口诀四：你想要提高产量，不要只增加机器数量（宽度），也不要只增加流水线长度（深度）。要两者平衡地、同步地增加，才能以最高效率利用工厂空间（计算资源）。
"""

# class InceptionA(torch.nn.Module):
#     def __init__(self, in_channels):
#         super().__init__()
#         self.branch1x1 = torch.nn.Conv2d(
#             in_channels=in_channels, out_channels=16, kernel_size=1
#         )

#         self.branch5x5_1 = torch.nn.Conv2d(in_channels, 16, 1)
#         self.branch5x5_2 = torch.nn.Conv2d(16, 24, kernel_size=5, padding=2)

#         self.branch3x3_1 = torch.nn.Conv2d(in_channels, 16, 1)
#         self.branch3x3_2 = torch.nn.Conv2d(16, 24, kernel_size=3, padding=1)
#         self.branch3x3_3 = torch.nn.Conv2d(24, 24, kernel_size=3, padding=1)

#         self.branch4 = torch.nn.Sequential(
#             torch.nn.MaxPool2d(kernel_size=3, stride=1, padding=1),  # 第1步
#             torch.nn.Conv2d(in_channels, 24, kernel_size=1),  # 第2步
#         )

#     def forward(self, x):
#         out1 = self.branch1x1(x)

#         out2 = self.branch5x5_2(self.branch5x5_1(x))
#         out3 = self.branch3x3_3(self.branch3x3_2(self.branch3x3_1(x)))

#         out4 = self.branch4(x)

#         outputs = [out1, out2, out3, out4]

#         return torch.cat(outputs, dim=1)


# class Net(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = torch.nn.Conv2d(1, 10, 5)
#         self.conv2 = torch.nn.Conv2d(88, 20, 5)

#         self.incep1 = InceptionA(in_channels=10)
#         self.incep2 = InceptionA(in_channels=20)

#         self.mp = torch.nn.MaxPool2d(2)
#         self.fc = torch.nn.Linear(1408, 10)

#     def forward(self, x):
#         in_size = x.size(0)

#         x = torch.nn.functional.relu(self.mp(self.conv1(x)))
#         x = self.incep1(x)
#         x = torch.nn.functional.relu(self.mp(self.conv2(x)))
#         x = self.incep2(x)
#         x = x.view(in_size, -1)
#         x = self.fc(x)

#         return x


# model = Net()
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.to(device)
# criterion = torch.nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)


# def train(epoch):
#     running_loss = 0.0
#     for batch_idx, data in enumerate(train_loader):
#         inputs, target = data
#         inputs, target = inputs.to(device), target.to(device)

#         optimizer.zero_grad()

#         outputs = model(inputs)
#         loss = criterion(outputs, target)
#         loss.backward()
#         optimizer.step()

#         running_loss += loss.item()
#         if batch_idx % 50 == 0:
#             print(
#                 "[%d,%5d] loss : %.3f" % (epoch + 1, batch_idx + 1, running_loss / 50)
#             )
#             running_loss = 0


# def test():
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for data in test_loader:
#             inputs, target = data
#             inputs, target = inputs.to(device), target.to(device)
#             outputs = model(inputs)
#             _, predicted = torch.max(outputs.data, dim=1)
#             total += target.size(0)
#             correct += (predicted == target).sum().item()

#         print(
#             "Accuracy on test set : %d %% [%d/%d]"
#             % (100 * correct / total, correct, total)
#         )


# if "__main__" == __name__:
#     for epoch in range(10):
#         train(epoch)
#         test()


# import torch
# from torchvision import transforms
# from torchvision import datasets
# from torch.utils.data import DataLoader
# import torch.nn.functional as F
# import torch.optim as optim

# batch_size = 256
# transform = transforms.Compose(
#     [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
# )


# train_dataset = datasets.MNIST(
#     root="./dataset/mniset/",
#     train=True,
#     download=True,
#     transform=transform,
# )

# train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

# test_dataset = datasets.MNIST(
#     root="./dataset/mniset/",
#     train=False,
#     download=True,
#     transform=transform,
# )

# test_loader = DataLoader(test_dataset, shuffle=True, batch_size=batch_size)


# class ResidualBlock(torch.nn.Module):
#     def __init__(self, channels):
#         super().__init__()
#         self.channels = channels
#         self.conv1 = torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1)
#         self.conv2 = torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1)

#     def forward(self, x):
#         y = torch.nn.functional.relu(self.conv1(x))
#         y = self.conv2(y)
#         return torch.nn.functional.relu(x + y)


# class Net(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv1 = torch.nn.Conv2d(1, 16, 5)
#         self.conv2 = torch.nn.Conv2d(16, 32, 5)

#         self.rblock1 = ResidualBlock(16)
#         self.rblock2 = ResidualBlock(32)

#         self.mp = torch.nn.MaxPool2d(2)
#         self.fc = torch.nn.Linear(512, 10)

#     def forward(self, x):
#         in_size = x.size(0)

#         x = self.mp(torch.nn.functional.relu(self.conv1(x)))
#         x = self.rblock1(x)
#         x = self.mp(torch.nn.functional.relu(self.conv2(x)))
#         x = self.rblock2(x)
#         x = x.view(in_size, -1)
#         x = self.fc(x)
#         return x


# model = Net()
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.to(device)
# criterion = torch.nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)


# def train(epoch):
#     running_loss = 0.0
#     for batch_idx, data in enumerate(train_loader):
#         inputs, target = data
#         inputs, target = inputs.to(device), target.to(device)

#         optimizer.zero_grad()

#         outputs = model(inputs)
#         loss = criterion(outputs, target)
#         loss.backward()
#         optimizer.step()

#         running_loss += loss.item()
#         if batch_idx % 50 == 0:
#             print(
#                 "[%d,%5d] loss : %.3f" % (epoch + 1, batch_idx + 1, running_loss / 50)
#             )
#             running_loss = 0


# def test():
#     correct = 0
#     total = 0
#     with torch.no_grad():
#         for data in test_loader:
#             inputs, target = data
#             inputs, target = inputs.to(device), target.to(device)
#             outputs = model(inputs)
#             _, predicted = torch.max(outputs.data, dim=1)
#             total += target.size(0)
#             correct += (predicted == target).sum().item()

#         print(
#             "Accuracy on test set : %d %% [%d/%d]"
#             % (100 * correct / total, correct, total)
#         )


# if "__main__" == __name__:
#     for epoch in range(10):
#         train(epoch)
#         test()


# import torch

# batch_size = 1
# seq_len = 3
# input_size = 4
# hidden_size = 2
# num_layers = 1

# cell = torch.nn.RNN(input_size=input_size, hidden_size=hidden_size,num_layers=num_layers)

# inputs = torch.randn(seq_len, batch_size, input_size)
# hidden = torch.zeros(num_layers,batch_size, hidden_size)

# out,hidden = cell(inputs,hidden)
# print("OutputSize:",out.shape)
# print("Output:",out)
# print("HiddenSize:",hidden.shape)
# print("Hidden:",hidden)


# import torch

# input_size = 4
# hidden_size = 4
# batch_size = 1
# num_layers = 1
# seq_len = 5

# idx2char = ["e", "h", "l", "o"]
# x_data = [1, 0, 2, 2, 3]
# y_data = [3, 1, 2, 3, 2]

# one_hot_loopup = [
#     [1, 0, 0, 0],
#     [0, 1, 0, 0],
#     [0, 0, 1, 0],
#     [0, 0, 0, 1],
# ]

# x_one_hot = [one_hot_loopup[x] for x in x_data]
# inputs = (
#     torch.Tensor(x_one_hot)
#     .view(-1, batch_size, input_size)
#     .view(-1, batch_size, input_size)
# )
# # labels = torch.LongTensor(y_data).view(-1, 1)
# # rnn这里不要view(-1,1)
# """
# outputs: 5行4列 → 5个样本，每个样本4个分数
# labels:  5行1列 → 5个样本，每个样本1个标签
# 这逻辑完全正确！

# 但PyTorch的规则是：
# # PyTorch要求：
# # outputs: (N, C) → 2D
# # labels:  (N,)   → 1D  ← 必须是1D！

# # 不是：
# # labels:  (N, 1) → 2D  ← PyTorch不接受！

# 所以虽然view(-1,1)是逻辑上的正确形式,但是pytorch要求为(N,)而不是(N,1)
# """
# labels = torch.LongTensor(y_data)


# # class Model(torch.nn.Module):
# #     def __init__(self, input_size, hidden_size, batch_size, num_layers):
# #         super().__init__()
# #         self.batch_size = batch_size
# #         self.input_size = input_size
# #         self.hidden_size = hidden_size
# #         self.num_layers = num_layers
# #         self.rnncell = torch.nn.RNNCell(
# #             input_size=self.input_size, hidden_size=self.hidden_size
# #         )

# #     def forward(self, input, hidden):
# #         hidden = self.rnncell(input, hidden)
# #         return hidden

# #     def init_hidden(self):
# #         return torch.zeros(self.batch_size, self.hidden_size)


# class Model(torch.nn.Module):
#     def __init__(self, input_size, hidden_size, batch_size, num_layers):
#         super().__init__()
#         self.batch_size = batch_size
#         self.input_size = input_size
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         self.rnn = torch.nn.RNN(
#             input_size=self.input_size,
#             hidden_size=self.hidden_size,
#             num_layers=self.num_layers,
#         )

#     def forward(self, input):
#         hidden = torch.zeros(self.num_layers, self.batch_size, self.hidden_size)
#         out, _ = self.rnn(input, hidden)
#         return out.view(-1, self.hidden_size)


# net = Model(input_size, hidden_size, batch_size, num_layers)
# criterion = torch.nn.CrossEntropyLoss()
# optimzer = torch.optim.Adam(net.parameters(), lr=0.01)

# # times = 10
# # for epoch in range(times):
# #     loss = 0
# #     optimzer.zero_grad()

# #     hidden = net.init_hidden()
# #     print("PredictedString:", end="")
# #     for input, label in zip(inputs, labels):
# #         hidden = net(input, hidden)
# #         loss += criterion(hidden, label)
# #         _, idx = hidden.max(dim=1)
# #         print(idx2char[idx.item()], end="")

# #     loss.backward()
# #     optimzer.step()
# #     print(",Epoch[%d/%d],loss=%.4f" % (epoch + 1, times, loss.item()))
# times = 100
# for epoch in range(times):
#     optimzer.zero_grad()
#     outputs = net(inputs)
#     loss = criterion(outputs, labels)
#     loss.backward()
#     optimzer.step()

#     _, idx = outputs.max(dim=1)
#     print("Preticted:", "".join([idx2char[x] for x in idx]), end="")
#     print(",Epoch[%d/%d],loss=%.4f" % (epoch + 1, times, loss.item()))


# import torch

# input_size = 4
# hidden_size = 4
# batch_size = 1
# num_layers = 2
# seq_len = 5
# embedding_size = 10
# num_class = 4
# idx2char = ["e", "h", "l", "o"]
# x_data = [[1, 0, 2, 2, 3]]  # (batch,seq_len)
# y_data = [3, 1, 2, 3, 2]  # (batch * seq_len)

# one_hot_loopup = [
#     [1, 0, 0, 0],
#     [0, 1, 0, 0],
#     [0, 0, 1, 0],
#     [0, 0, 0, 1],
# ]

# inputs = torch.LongTensor(x_data)
# labels = torch.LongTensor(y_data)


# class Model(torch.nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.emb = torch.nn.Embedding(input_size, embedding_size)
#         self.rnn = torch.nn.RNN(
#             embedding_size, hidden_size, num_layers, batch_first=True
#         )
#         self.fc = torch.nn.Linear(hidden_size, num_class)

#     def forward(self, x):
#         hidden = torch.zeros(num_layers, x.size(0), hidden_size)
#         x = self.emb(x)
#         x, _ = self.rnn(x, hidden)
#         x = self.fc(x)
#         return x.view(-1, num_class)


# net = Model()
# criterion = torch.nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(net.parameters(), lr=0.05)

# times = 15
# for epoch in range(times):
#     optimizer.zero_grad()
#     outputs = net(inputs)
#     loss = criterion(outputs, labels)
#     loss.backward()
#     optimizer.step()

#     _, idx = outputs.max(dim=1)
#     idx = idx.data.numpy()
#     print("Predicted:", "".join([idx2char[x] for x in idx]), end="")
#     print(",Epoch [%d]/%d,loss=%.4f" % (epoch + 1, times, loss.item()))


# import csv
# import torch
# from torch.utils.data import DataLoader
# from torch.utils.data import Dataset
# import time


# class NameDataset(Dataset):
#     def __init__(self, is_train_set=True):
#         filename = (
#             "dataset/names_train.csv" if is_train_set else "dataset/names_test.csv"
#         )
#         with open(filename, "rt") as f:
#             reader = csv.reader(f)
#             rows = list(reader)

#         self.names = [row[0] for row in rows]
#         self.len = len(rows)
#         self.contries = [row[1] for row in rows]
#         self.country_list = list(sorted(set(self.contries)))
#         self.country_dict = self.getCnuntryDict()
#         self.contry_num = len(self.country_list)

#     def __getitem__(self, index):
#         return self.names[index], self.country_dict[self.contries[index]]

#     def __len__(self):
#         return self.len

#     def getCnuntryDict(self):
#         country_dict = dict()
#         for idx, country_name in enumerate(self.country_list):
#             country_dict[country_name] = idx
#         return country_dict

#     def idx2country(self, index):
#         return self.country_list[index]

#     def getCountryNum(self):
#         return self.contry_num


# HIDDEN_SIZE = 100
# BATCH_SIZE = 256
# N_LAYER = 2
# N_EPOCH = 100
# N_CHARS = 128
# N_EPOCHS = 20  # 训练轮数
# USE_GPU = torch.cuda.is_available()

# train_set = NameDataset(True)
# train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
# test_set = NameDataset(False)
# test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

# N_COUNTRY = train_set.getCountryNum()  # 输出维度
# # N_CHARS = 128


# class RNNClassifier(torch.nn.Module):
#     def __init__(
#         self, input_size, hidden_size, output_size, n_layer=1, bidirectional=True
#     ):
#         super().__init__()
#         self.hidden_size = hidden_size
#         self.n_layers = n_layer
#         self.n_directional = 2 if bidirectional else 1

#         self.embedding = torch.nn.Embedding(input_size, hidden_size)
#         self.gru = torch.nn.GRU(
#             hidden_size, hidden_size, n_layer, bidirectional=bidirectional
#         )
#         self.fc = torch.nn.Linear(hidden_size * self.n_directional, output_size)

#     def _init_hidden(self, batch_size):
#         hidden = torch.zeros(
#             self.n_layers * self.n_directional, batch_size, self.hidden_size
#         )
#         return create_tensor(hidden)

#     def forward(self, input, seq_len):
#         input = input.t()  # 矩阵的转置
#         batch_size = input.size(1)

#         hidden = self._init_hidden(batch_size)
#         embedding = self.embedding(input)

#         gru_input = torch.nn.utils.rnn.pack_padded_sequence(embedding, seq_len.cpu())

#         output, hidden = self.gru(gru_input, hidden)
#         if self.n_directional == 2:
#             hidden_cat = torch.cat([hidden[-1], hidden[-2]], dim=1)
#         else:
#             hidden_cat = hidden[-1]

#         fc_output = self.fc(hidden_cat)
#         return fc_output


# def name2list(name):
#     arr = [ord(c) for c in name]
#     return arr, len(arr)


# def create_tensor(tensor):
#     if USE_GPU:
#         device = torch.device("cuda:0")
#         tensor = tensor.to(device)

#     return tensor


# def make_tensor(names, countries):
#     # sequence_and_lengths = [name2list(name) for name in names]
#     # name_sequences = [sl[0] for sl in sequence_and_lengths]
#     # seq_lengths = torch.LongTensor([sl[1] for sl in sequence_and_lengths])

#     name_sequences, seq_lengths_list = zip(*(name2list(name) for name in names))
#     seq_lengths = torch.LongTensor(list(seq_lengths_list))
#     countries = countries.long()  # ?

#     # S*B形状,高度是S,宽度是B
#     seq_tensor = torch.zeros(len(name_sequences), seq_lengths.max()).long()
#     for idx, (seq, seq_len) in enumerate(zip(name_sequences, seq_lengths)):
#         seq_tensor[idx, :seq_len] = torch.LongTensor(seq)

#     seq_lengths, perm_idx = seq_lengths.sort(dim=0, descending=True)
#     seq_tensor = seq_tensor[perm_idx]
#     countries = countries[perm_idx]

#     return (
#         create_tensor(seq_tensor),
#         create_tensor(seq_lengths),
#         create_tensor(countries),
#     )


# def time_since(since):
#     now = time.time()
#     s = now - since
#     m = int(s // 60)
#     s -= m * 60
#     return f"{m}m {s:.0f}s"


# # model = RNNClassifier(INPUT)
# def train_model():
#     total_loss = 0
#     for i, (names, countries) in enumerate(train_loader, 1):
#         inputs, seq_lengths, target = make_tensor(names, countries)
#         output = classifier(inputs, seq_lengths)
#         loss = criterion(output, target)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         total_loss += loss.item()
#         if i % 10 == 0:
#             print(f"[{time_since(start)}] Epoch {epoch} ", end="")
#             print(f"[{i * len(inputs)}/{len(train_set)}] ", end="")
#             print(f"loss={total_loss / (i * len(inputs))}")
#     return total_loss


# def test_model():
#     correct = 0
#     total = len(test_set)
#     print("evaluating trained model...")
#     with torch.no_grad():
#         for i, (names, countries) in enumerate(test_loader):
#             inputs, seq_lengths, target = make_tensor(names, countries)
#             output = classifier(inputs, seq_lengths)
#             pred = output.max(dim=1, keepdim=True)[1]
#             correct += pred.eq(target.view_as(pred)).sum().item()

#         percent = "%.2f" % (100 * correct / total)
#         print(f"Test set : Accuracy {correct/total} {percent} %")

#     return correct / total


# # 创建模型、优化器和损失函数
# classifier = RNNClassifier(
#     N_CHARS, HIDDEN_SIZE, N_COUNTRY, n_layer=N_LAYER, bidirectional=True
# )
# classifier = create_tensor(classifier)

# criterion = torch.nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)


# # 训练和测试流程
# if __name__ == "__main__":
#     start = time.time()
#     print("Training for %d epochs..." % N_EPOCHS)

#     best_accuracy = 0
#     for epoch in range(1, N_EPOCHS + 1):
#         print(f"\nEpoch {epoch}")

#         # 训练
#         classifier.train()
#         train_model()

#         # 测试
#         classifier.eval()
#         accuracy = test_model()

#         # 保存最佳模型
#         if accuracy > best_accuracy:
#             best_accuracy = accuracy
#             torch.save(classifier.state_dict(), "best_rnn_classifier.pth")
#             print(f"Best model saved with accuracy: {accuracy*100:.2f}%")

#     print(f"\nTraining finished. Best accuracy: {best_accuracy*100:.2f}%")
