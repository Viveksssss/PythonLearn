import torch
from torch import optim
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # 线性变换 + 分头
        Q = self.W_Q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        # 形状: (batch, n_heads, seq_len, d_k)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 加权求和
        context = torch.matmul(attn_weights, V)  # (batch, n_heads, seq_len, d_k)
        # 合并头
        context = (
            context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        )
        out = self.W_O(context)
        return out, attn_weights


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        # 自注意力：Q=K=V=x （来自编码器输入）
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
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # 1. 掩码自注意力：Q=K=V=x （解码器输入）
        self_out, _ = self.masked_self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(self_out))

        # 2. 交叉注意力：Q=x (解码器), K=encoder_output, V=encoder_output
        cross_out, _ = self.cross_attn(x, encoder_output, encoder_output, mask=src_mask)
        x = self.norm2(x + self.dropout2(cross_out))

        # 3. 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=512,
        n_heads=8,
        d_ff=2048,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dropout=0.1,
        max_len=5000,
    ):
        super().__init__()
        self.encoder_embed = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embed = nn.Embedding(tgt_vocab_size, d_model)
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
        # 编码器部分
        src_emb = self.pos_encoding(self.encoder_embed(src) * math.sqrt(self.d_model))
        encoder_output = src_emb
        for layer in self.encoder_layers:
            encoder_output = layer(encoder_output, src_mask)
        # encoder_output 形状: (batch, src_len, d_model)

        # 解码器部分
        tgt_emb = self.pos_encoding(self.decoder_embed(tgt) * math.sqrt(self.d_model))
        decoder_output = tgt_emb
        for layer in self.decoder_layers:
            decoder_output = layer(decoder_output, encoder_output, src_mask, tgt_mask)
        # decoder_output 形状: (batch, tgt_len, d_model)

        output = self.fc_out(decoder_output)  # (batch, tgt_len, tgt_vocab_size)
        return output


def generate_square_subsequent_mask(sz):
    mask = torch.triu(torch.ones(sz, sz), diagonal=1)
    mask = mask.masked_fill(mask == 1, float("-inf"))
    return mask


def create_pad_mask(seq, pad_idx):
    # seq: (batch, seq_len)
    # 返回 (batch, 1, 1, seq_len) 方便广播
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


# --- 1. 超参数设置 ---
SRC_VOCAB_SIZE = 1000
TGT_VOCAB_SIZE = 1200
D_MODEL = 512
N_HEADS = 8
D_FF = 2048
NUM_ENCODER_LAYERS = 3   # 用小一些的模型快速测试
NUM_DECODER_LAYERS = 3
DROPOUT = 0.1
BATCH_SIZE = 32
SRC_LEN = 10
TGT_LEN = 12
PAD_IDX = 0


# --- 2. 实例化模型 ---
model = Transformer(
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    d_model=D_MODEL,
    n_heads=N_HEADS,
    d_ff=D_FF,
    num_encoder_layers=NUM_ENCODER_LAYERS,
    num_decoder_layers=NUM_DECODER_LAYERS,
    dropout=DROPOUT
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

# --- 3. 构造假数据 ---
src = torch.randint(1, SRC_VOCAB_SIZE, (BATCH_SIZE, SRC_LEN)).to(device)  # 避开0（PAD）
tgt = torch.randint(1, TGT_VOCAB_SIZE, (BATCH_SIZE, TGT_LEN)).to(device)

# 人为在部分序列末尾加一些 PAD，让测试更真实
for i in range(BATCH_SIZE):
    src[i, -2:] = PAD_IDX    # 每个源句最后两个位置设为 PAD
    tgt[i, -1:] = PAD_IDX    # 目标句最后一个位置设为 PAD

src_pad_mask = create_pad_mask(src, PAD_IDX).to(device)       # (B, 1, 1, SRC_LEN)
tgt_pad_mask = create_pad_mask(tgt, PAD_IDX).to(device)       # (B, 1, 1, TGT_LEN)
tgt_sub_mask = generate_square_subsequent_mask(TGT_LEN).to(device)  # (TGT_LEN, TGT_LEN)
# 组合掩码：既不能看未来，也不能看 PAD
tgt_mask = tgt_pad_mask & tgt_sub_mask.bool()   # 注意这里需要 bool 类型
optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
for epoch in range(500):
    optimizer.zero_grad()
    output = model(src, tgt, src_mask=src_pad_mask, tgt_mask=tgt_mask)
    loss = criterion(output.view(-1, TGT_VOCAB_SIZE), tgt.view(-1))
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")