import torch
import torch.nn as nn
from torch.nn import functional as F

# 1. 设置设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 2. 加载 Checkpoint
print("正在加载模型...")
checkpoint = torch.load('nanogpt_checkpoint.pt', map_location=device)

# 3. 恢复超参数 (必须在初始化模型之前设置这些全局变量，因为原代码依赖它们)
config = checkpoint['config']
n_embd = config['n_embd']
n_head = config['n_head']
n_layer = config['n_layer']
block_size = config['block_size']
dropout = config['dropout']

# 4. 恢复词表和编解码函数
chars = checkpoint['chars']
vocab_size = checkpoint['vocab_size']
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# 5. 复制模型类定义
# (这里必须把 gpt.py 中的 Head, MultiHeadAttention, FeedFoward, Block, GPTLanguageModel 类完全复制过来)
# 为了演示简洁，我这里简写了，你需要把原文件里的类定义代码粘贴到这里:
# ---------------------------------------------------------------------------
class Head(nn.Module):
    # ... (粘贴原代码内容) ...
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    # ... (粘贴原代码内容) ...
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    # ... (粘贴原代码内容) ...
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    # ... (粘贴原代码内容) ...
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    # ... (粘贴原代码内容) ...
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
# ---------------------------------------------------------------------------

# 6. 初始化模型并加载权重
model = GPTLanguageModel()
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval() # 切换到评估模式 (关闭 dropout 等)

print("模型加载成功！开始生成...")

# 7. 开始生成
# 可以从一个空字符开始，或者你可以自定义 prompt
start_str = "\n"
context_idx = encode(start_str)
context_tensor = torch.tensor(context_idx, dtype=torch.long, device=device).unsqueeze(0) # (1, T)

with torch.no_grad(): # 推理时不需要计算梯度，节省内存
    output_indices = model.generate(context_tensor, max_new_tokens=500)
    output_text = decode(output_indices[0].tolist())
    print("------------------------------------------------")
    print(output_text)
    print("------------------------------------------------")

import time


def generate_with_visualization(model, idx, max_new_tokens, top_k=5):
    """
    idx: 初始上下文 (B, T)
    max_new_tokens: 生成多少个字符
    top_k: 显示概率最高的前k个候选
    """
    print("开始生成... (每步展示 Softmax 概率分布)\n")

    generated_text = ""

    # 确保模型在 eval 模式
    model.eval()

    with torch.no_grad():
        for i in range(max_new_tokens):
            # 1. 截断上下文
            idx_cond = idx[:, -block_size:]

            # 2. 模型前向传播
            logits, _ = model(idx_cond)
            # 获取最后一个时间步的 logits (B, C)
            logits = logits[:, -1, :]

            # 3. 计算 Softmax 概率
            probs = F.softmax(logits, dim=-1)

            # 4. 获取概率最高的 top_k 个候选
            # vals 是概率值，inds 是字符索引
            vals, inds = torch.topk(probs, k=top_k)

            # --- 可视化打印部分 ---
            print(f"\n--- Step {i + 1} ---")

            # 打印 Top-K 候选
            for j in range(top_k):
                p = vals[0][j].item()  # 概率
                token_id = inds[0][j].item()  # 索引
                char = itos[token_id]  # 对应的字符

                # 为了打印整齐，将换行符等特殊字符转义显示
                display_char = repr(char)

                # 制作一个简单的 ASCII 概率条
                bar_len = int(p * 20)  # 满概率长度为20
                bar = '█' * bar_len + '░' * (20 - bar_len)

                print(f"候选 {j + 1}: {display_char:<6} 概率: {p:.4f} |{bar}|")

            # 5. 实际采样 (决定下一步走哪里)
            # 这里我们使用 multinomial 进行随机采样
            idx_next = torch.multinomial(probs, num_samples=1)

            # 获取实际选中的字符
            chosen_token_id = idx_next.item()
            chosen_char = itos[chosen_token_id]

            # 如果选中的不是概率最高的（虽然概率低但也可能被选中），标红或特别显示
            is_greedy = (chosen_token_id == inds[0][0].item())
            status = "✅ (首选)" if is_greedy else "🎲 (随机冒险)"

            print(f"👉 最终选择: {repr(chosen_char)} {status}")

            # 6. 更新上下文
            idx = torch.cat((idx, idx_next), dim=1)
            generated_text += chosen_char

            # 稍微暂停一下，方便肉眼观察（可选）
            time.sleep(0.2)

    print("\n\n====== 完整生成结果 ======")
    print(generated_text)
    print("==========================")
    return idx


# --- 调用方式 ---

# 准备初始上下文 (例如换行符)
context = torch.zeros((1, 1), dtype=torch.long, device=device)

# 运行可视化推理（生成 20 个字符）
generate_with_visualization(model, context, max_new_tokens=30)