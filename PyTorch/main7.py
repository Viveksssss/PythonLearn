import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import math

# ============================================
# 1. 数据预处理
# ============================================
transform = transforms.Compose(
    [
        transforms.ToTensor(),  # (1, 28, 28)，值范围 [0,1]
        transforms.Normalize((0.1307,), (0.3081,)),  # MNIST 标准归一化
    ]
)

train_dataset = datasets.MNIST(
    root="./dataset/mnist/",
    train=True,
    download=True,
    transform=transform,
)
train_loader = DataLoader(train_dataset, shuffle=True, batch_size=32)

test_dataset = datasets.MNIST(
    root="./dataset/mnist/",
    train=False,
    download=True,
    transform=transform,
)
test_loader = DataLoader(test_dataset, shuffle=False, batch_size=32)


# ============================================
# 2. 把 Transformer 改成图像分类模型
# ============================================
class ImageTransformer(nn.Module):
    def __init__(
        self,
        image_size=28,  # MNIST 图片大小
        patch_size=7,  # 把 28x28 切成 4x4 个 7x7 的小块
        num_classes=10,  # 0-9 数字分类
        d_model=256,  # 模型维度（减小以适应小任务）
        n_heads=8,
        d_ff=512,
        num_encoder_layers=4,
        dropout=0.1,
        max_len=100,
    ):
        super().__init__()

        self.patch_size = patch_size
        num_patches = (image_size // patch_size) ** 2  # 4×4 = 16 个 patch

        # 把每个 patch 投影到 d_model 维度
        self.patch_embed = nn.Linear(patch_size * patch_size, d_model)

        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # CLS Token（参考 ViT）
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # 只用编码器（不需要解码器，因为这是分类任务）
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(d_model, n_heads, d_ff, dropout)
                for _ in range(num_encoder_layers)
            ]
        )

        # 分类头
        self.fc_out = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, 1, 28, 28)
        batch_size = x.size(0)

        # 切成 patches: (batch, 1, 28, 28) → (batch, num_patches, patch_size*patch_size)
        x = x.unfold(2, self.patch_size, self.patch_size).unfold(
            3, self.patch_size, self.patch_size
        )
        x = x.contiguous().view(batch_size, 1, -1, self.patch_size * self.patch_size)
        x = x.squeeze(1)  # (batch, num_patches, patch_size*patch_size)

        # 线性投影到 d_model
        x = self.patch_embed(x)  # (batch, num_patches, d_model)

        # 添加 CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (batch, 1+num_patches, d_model)

        # 位置编码
        x = self.pos_encoding(x)

        # 编码器
        for layer in self.encoder_layers:
            x = layer(x, src_mask=None)  # 分类任务不需要 mask

        # 取 CLS token 的输出做分类
        cls_out = x[:, 0, :]  # (batch, d_model)
        out = self.fc_out(self.dropout(cls_out))

        return out


# ============================================
# 3. 训练和测试
# ============================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ImageTransformer(
    image_size=28,
    patch_size=7,
    num_classes=10,
    d_model=256,
    n_heads=8,
    d_ff=512,
    num_encoder_layers=4,
    dropout=0.1,
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
EPOCHS = 10

for epoch in range(EPOCHS):
    # 训练
    model.train()
    total_loss, total_correct, total_samples = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_correct += (output.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    train_acc = total_correct / total_samples * 100

    # 测试
    model.eval()
    test_correct, test_samples = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            test_correct += (output.argmax(dim=1) == labels).sum().item()
            test_samples += labels.size(0)

    test_acc = test_correct / test_samples * 100

    print(
        f"Epoch {epoch+1:2d} | Loss: {total_loss/len(train_loader):.4f} | "
        f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%"
    )
