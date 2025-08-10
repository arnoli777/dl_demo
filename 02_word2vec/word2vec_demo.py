import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import Counter
import random

# 简单的Word2Vec Skip-gram模型demo（中英文注释）
# 训练目标：给定中心词预测上下文词

# 1. 构造小型语料
corpus = "we are learning word2vec with pytorch . word2vec is a popular nlp model ."
words = corpus.lower().split()
vocab = list(set(words))
vocab_size = len(vocab)
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = {i: w for i, w in enumerate(vocab)}

# 2. 生成训练样本（Skip-gram）
def generate_skipgram_data(words, window_size=2):
    pairs = []
    for i, center in enumerate(words):
        for j in range(max(0, i-window_size), min(len(words), i+window_size+1)):
            if i != j:
                pairs.append((center, words[j]))
    return pairs

pairs = generate_skipgram_data(words, window_size=2)

# 3. 定义Word2Vec模型
class Word2Vec(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)
    def forward(self, center, context):
        center_emb = self.in_embed(center)  # (batch, embed_dim)
        context_emb = self.out_embed(context)  # (batch, embed_dim)
        score = torch.sum(center_emb * context_emb, dim=1)
        return score

# 4. 训练
embed_dim = 32
model = Word2Vec(vocab_size, embed_dim)
optimizer = optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss()

# 构造正负样本
all_indices = list(range(vocab_size))
def get_negative_samples(pos_idx, num_neg=4):
    negs = []
    while len(negs) < num_neg:
        neg = random.choice(all_indices)
        if neg != pos_idx:
            negs.append(neg)
    return negs

for epoch in range(100):
    total_loss = 0
    random.shuffle(pairs)
    for center_word, context_word in pairs:
        center_idx = torch.tensor([word2idx[center_word]])
        context_idx = torch.tensor([word2idx[context_word]])
        # 正样本
        pos_score = model(center_idx, context_idx)
        pos_label = torch.ones(1)
        loss = loss_fn(pos_score, pos_label)
        # 负样本
        neg_indices = get_negative_samples(context_idx.item())
        neg_indices = torch.tensor(neg_indices)
        neg_score = model(center_idx.repeat(len(neg_indices)), neg_indices)
        neg_label = torch.zeros(len(neg_indices))
        loss += loss_fn(neg_score, neg_label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# 5. 查看词向量
embeddings = model.in_embed.weight.data.numpy()
print("Word embeddings (部分):")
for i, w in enumerate(vocab[:5]):
    print(f"{w}: {embeddings[i][:5]}")
