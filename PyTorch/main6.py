import torch
import torch.nn as nn
import math
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        """
        Args:
            d_model: 词嵌入维度（如512）
            max_len: 支持的最大序列长度
            dropout: dropout比例，防止过拟合
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(0, max_len).unsqueeze(1).float()

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0)) / d_model
        )

        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数列
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1,max_len,d_model)

        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            加入位置信息的序列表示
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        """
        Args:
            d_model: 模型维度
            n_heads: 注意力头数
            dropout: dropout比例
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model必须整除n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 每个头处理的维度,如果是8个头,每个头处理64维

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch, seq_len, d_model)
            key: (batch, seq_len, d_model)
            value: (batch, seq_len, d_model)
            mask: 可选的掩码
        Returns:
            output: 注意力输出
            attn_weights: 注意力权重
        """
        batch_size = query.size(0)

        # 步骤1: 线性变换
        # query: (32, 100, 512)
        # W_Q(query): (32, 100, 512)

        # 步骤2: 拆分成多头
        # view(batch_size, -1, n_heads, d_k)
        # (32, 100, 512) -> (32, 100, 8, 64)
        #                    批 长 头 每头维度

        # 步骤3: 转置，把n_heads维度提前(transpose)
        # (32, 100, 8, 64) -> (32, 8, 100, 64)
        #                     批 头 长 每头维度
        Q = self.W_Q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        atten_weights = F.softmax(scores, dim=-1)
        atten_weights = self.dropout(atten_weights)

        context = torch.matmul(atten_weights, V)
        context = (
            context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        )
        # context = context.transpose(1, 2).reshape(batch_size, -1, self.d_model)
        out = self.W_O(context)
        return out, atten_weights


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        Args:
            d_model: 输入输出维度
            d_ff: 隐藏层维度（通常是d_model的4倍）
            dropout: dropout比例
        """

        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model)
        """

        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        # 层归一化（Layer Normalization）
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Dropout用于残差连接
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        """
        Args:
            x: 输入 (batch, seq_len, d_model)
            src_mask: 源序列掩码（用于忽略padding）
        Returns:
            编码后的表示
        """

        attn_out, _ = self.self_attn(x, x, x, mask=src_mask)

        x = self.norm1(x + self.dropout1(attn_out))

        ffn_out = self.ffn(x)

        x = self.norm2(x + self.dropout2(ffn_out))

        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()

        self.masked_self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        Args:
            x: 解码器输入 (batch, tgt_len, d_model)
            encoder_output: 编码器输出 (batch, src_len, d_model)
            src_mask: 源序列padding掩码
            tgt_mask: 目标序列掩码（防止看到未来+padding）
        Returns:
            解码后的表示
        """
        self_out, _ = self.masked_self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(self_out))

        cross_out, _ = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout2(cross_out))

        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))

        return x


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,  # 源语言词表大小
        tgt_vocab_size,  # 目标语言词表大小
        d_model=512,  # 模型维度
        n_heads=8,  # 注意力头数
        d_ff=2048,  # 前馈网络隐藏层维度
        num_encoder_layers=6,  # 编码器层数
        num_decoder_layers=6,  # 解码器层数
        dropout=0.1,  # dropout比例
        max_len=5000,  # 最大序列长度
    ):
        super().__init__()

        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)

        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(d_model, n_heads, d_ff, dropout)
                for _ in range(num_encoder_layers)
            ]
        )

        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(d_model, n_heads, d_ff, dropout)
                for _ in range(num_decoder_layers)
            ]
        )

        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self.d_model = d_model

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Args:
            src: 源序列 (batch, src_len)
            tgt: 目标序列 (batch, tgt_len)
            src_mask: 源序列掩码
            tgt_mask: 目标序列掩码
        Returns:
            output: (batch, tgt_len, tgt_vocab_size)
        """

        # 1.词嵌入+缩放 乘math.sqrt(self.d_model)放大初始的特征,防止被位置参数混杂
        src_emb = self.encoder_embedding(src) * math.sqrt(self.d_model)
        # 2.位置编码
        src_emb = self.pos_encoding(src_emb)
        # 3.通过所有编码器层
        encoder_output = src_emb
        for layer in self.encoder_layers:
            encoder_output = layer(encoder_output, src_mask)

        # 解码器部分
        tgt_emb = self.decoder_embedding(tgt) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoding(tgt_emb)
        decoder_output = tgt_emb
        for layer in self.decoder_layers:
            decoder_output = layer(decoder_output, encoder_output, src_mask, tgt_mask)

        output = self.fc_out(decoder_output)

        return output


def generate_square_subsequent_mask(sz):
    """
    生成上三角掩码，防止解码器看到未来信息
    Args:
        sz: 序列长度
    Returns:
        掩码矩阵 (sz, sz)
    """
    # 创建上三角矩阵
    mask = torch.tril(torch.ones(sz, sz))
    return mask


def create_pad_mask(seq, pad_idx=0):
    """
    创建padding掩码，忽略填充位置

    Args:
        seq: 输入序列 (batch, seq_len)
        pad_idx: padding token的索引
    Returns:
        掩码 (batch, 1, 1, seq_len)
    """
    # 标记非padding位置为True
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


SRC_VOCAB_SIZE = 1000
TGT_VOCAB_SIZE = 1200
D_MODEL = 512
N_HEADS = 8
D_FF = 2048
NUM_ENCODER_LAYERS = 6
NUM_DECODER_LAYERS = 6
DROPOUT = 0.1
BATCH_SIZE = 32
SRC_LEN = 10
TGT_LEN = 12
PAD_IDX = 0
EPOCHS = 100

model = Transformer(
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    d_model=D_MODEL,
    n_heads=N_HEADS,
    d_ff=D_FF,
    num_encoder_layers=NUM_ENCODER_LAYERS,
    num_decoder_layers=NUM_DECODER_LAYERS,
    dropout=DROPOUT,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 数据集迭代器
num_train = 256
train_src = torch.randint(1, SRC_VOCAB_SIZE, (num_train, SRC_LEN))
train_tgt = torch.randint(1, TGT_VOCAB_SIZE, (num_train, TGT_LEN))
dataset = torch.utils.data.TensorDataset(train_src, train_tgt)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

# 创建掩码
src_pad_mask = create_pad_mask(train_src, PAD_IDX).to(device)
tgt_pad_mask = create_pad_mask(train_tgt, PAD_IDX).to(device)
tgt_sub_mask = generate_square_subsequent_mask(TGT_LEN).to(device)
tgt_mask = tgt_pad_mask & tgt_sub_mask.bool()

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)


for epoch in range(EPOCHS):
    total_loss = 0
    total_correct = 0
    total_tokens = 0

    for src, tgt in dataloader:
        src, tgt = src.to(device), tgt.to(device)

        # Teacher Forcing：Decoder输入/输出分离
        tgt_input = tgt[:, :-1]  # 去掉最后一个token
        tgt_output = tgt[:, 1:]  # 去掉第一个token

        # 创建mask（注意根据实际数据长度动态生成）
        src_pad_mask = create_pad_mask(src, PAD_IDX).to(device)
        tgt_pad_mask = create_pad_mask(tgt_input, PAD_IDX).to(device)
        tgt_sub_mask = generate_square_subsequent_mask(tgt_input.size(1)).to(device)
        tgt_mask = tgt_pad_mask & tgt_sub_mask.bool()

        optimizer.zero_grad()
        output = model(src, tgt_input, src_mask=src_pad_mask, tgt_mask=tgt_mask)

        # 计算损失（忽略PAD位置）
        loss = criterion(
            output.reshape(-1, output.size(-1)),  # (batch*seq_len, vocab_size)
            tgt_output.reshape(-1),  # (batch*seq_len,)
        )
        loss.backward()
        optimizer.step()

        # 统计准确率（忽略PAD位置）
        pred = output.argmax(dim=-1)  # (batch, seq_len, vocab_size) -> (batch, seq_len)
        non_pad = tgt_output != PAD_IDX  # 只统计非PAD位置
        correct = (pred == tgt_output) & non_pad

        total_loss += loss.item()
        total_correct += correct.sum().item()
        total_tokens += non_pad.sum().item()

    # 每个epoch输出一次
    avg_loss = total_loss / len(dataloader)
    accuracy = total_correct / total_tokens * 100 if total_tokens > 0 else 0
    print(f"Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}%")
    if accuracy == 100:
        break
