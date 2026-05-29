import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

torch.manual_seed(42)


class NameDataset(Dataset):
    def __init__(self, filepath):
        self.names = []
        self.countries = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line:
                    parts = line.split(",")
                    if len(parts) == 2:
                        self.names.append(parts[0].strip())
                        self.countries.append(parts[1].strip())

        all_chars = set()
        for name in self.names:
            all_chars.update(name.lower())

        self.chars = list(all_chars)
        self.char_to_idx = {ch: i + 1 for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars) + 1
        self.max_len = max([len(name) for name in self.names])

        unique_countries = list(set(self.countries))
        self.country_to_idx = {country: i for i, country in enumerate(unique_countries)}
        self.idx_to_country = {i: country for i, country in enumerate(unique_countries)}
        self.num_classes = len(unique_countries)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index].lower()
        country = self.countries[index]

        encoded = [self.char_to_idx[ch] for ch in name]
        padded = encoded + [0] * (self.max_len - len(encoded))
        return torch.tensor(padded, dtype=torch.long), torch.tensor(
            self.country_to_idx[country], dtype=torch.long
        )


train_dataset = NameDataset("./dataset/names_train.csv")
test_dataset = NameDataset("./dataset/names_test.csv")
vocab_size = train_dataset.vocab_size
max_len = train_dataset.max_len
num_classes = train_dataset.num_classes
char_to_idx = train_dataset.char_to_idx
idx_to_country = train_dataset.idx_to_country

print(f"词汇表大小: {vocab_size}")
print(f"最长名字: {max_len}")
print(f"类别数: {num_classes}")


batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


class LSTMClassifier(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        embeded = self.embedding(x)
        lstm_out, (h_n, c_n) = self.lstm(embeded)
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        return output


model = LSTMClassifier(vocab_size, 64, 64, num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

print(f"模型参数量: {sum(p.numel() for p in model.parameters())}")


# 训练


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for names, labels in loader:
        optimizer.zero_grad()
        outputs = model(names)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs, dim=1)
        # print(predicted)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return total_loss / len(loader), correct / total


def test_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for names, labels in loader:
            outputs = model(names)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.append(predicted)
            all_labels.append(labels)

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    return total_loss / len(loader), correct / total, all_preds, all_labels


num_epochs = 15
train_losses, test_losses = [], []
train_accs, test_accs = [], []


print("\n开始训练...")
for epoch in range(num_epochs):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    test_loss, test_acc, _, _ = test_epoch(model, test_loader, criterion)

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)

    if (epoch + 1) % 3 == 0:
        print(
            f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {train_loss:.4f} Test Acc: {test_acc:.4f},Accurency:{(train_acc*100):.4f}%"
        )


# 在第7步评估后添加详细对比

# ============================================
# 7. 详细对比分析
# ============================================
test_loss, test_acc, test_preds, test_labels = test_epoch(model, test_loader, criterion)
print(f"\n最终测试准确率: {test_acc:.4f}")

# 各类别准确率
print("\n各类别准确率:")
for i, country in idx_to_country.items():
    mask = test_labels == i
    if mask.sum() > 0:
        acc = (test_preds[mask] == test_labels[mask]).sum().item() / mask.sum().item()
        print(f"  {country}: {acc:.4f} ({mask.sum().item()} 样本)")

# 随机抽取一些样本展示预测对比
print("\n" + "=" * 60)
print("预测对比（随机抽取20个测试样本）")
print("=" * 60)
print(f"{'真实名字':<20} {'真实国家':<15} {'预测国家':<15} {'结果':<10}")
print("-" * 60)

# 随机选择20个样本展示
indices = torch.randperm(len(test_preds))[:20]
correct_count = 0

# 需要获取原始名字，从test_dataset中获取
for idx in indices:
    name_tensor, label_tensor = test_dataset[idx]
    # 解码名字（去掉padding）
    name_chars = []
    for char_idx in name_tensor:
        if char_idx != 0:  # 不是padding
            # 找到字符
            for char, idx_val in char_to_idx.items():
                if idx_val == char_idx:
                    name_chars.append(char)
                    break
    original_name = "".join(name_chars)

    true_country = idx_to_country[label_tensor.item()]
    pred_country = idx_to_country[test_preds[idx].item()]
    is_correct = "✓" if true_country == pred_country else "✗"

    if is_correct == "✓":
        correct_count += 1

    print(f"{original_name:<20} {true_country:<15} {pred_country:<15} {is_correct:<10}")

print(f"\n这20个样本的准确率: {correct_count}/20 = {correct_count/20:.2%}")

# 错误样本分析
print("\n" + "=" * 60)
print("错误预测样本")
print("=" * 60)
error_indices = (test_preds != test_labels).nonzero().squeeze()
if len(error_indices) > 0:
    if error_indices.dim() == 0:
        error_indices = [error_indices]
    print(f"共有 {len(error_indices)} 个错误预测:")
    for idx in error_indices[:10]:  # 最多显示10个
        name_tensor, label_tensor = test_dataset[idx]
        name_chars = []
        for char_idx in name_tensor:
            if char_idx != 0:
                for char, idx_val in char_to_idx.items():
                    if idx_val == char_idx:
                        name_chars.append(char)
                        break
        original_name = "".join(name_chars)
        true_country = idx_to_country[label_tensor.item()]
        pred_country = idx_to_country[test_preds[idx].item()]
        print(f"  {original_name}: 真实={true_country}, 预测={pred_country}")
else:
    print("没有错误预测！")
