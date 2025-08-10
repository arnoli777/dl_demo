import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

# Simple RNN for character-level language modeling
# Predict the next character given a sequence

# Sample text data
text = "hello pytorch rnn example. this is a simple demo for language modeling."
chars = sorted(list(set(text)))
char2idx = {ch: i for i, ch in enumerate(chars)}
idx2char = {i: ch for i, ch in enumerate(chars)}
vocab_size = len(chars)
seq_length = 10
hidden_size = 64

# Prepare dataset
inputs = []
targets = []
for i in range(len(text) - seq_length):
    inputs.append([char2idx[ch] for ch in text[i:i+seq_length]])
    targets.append(char2idx[text[i+seq_length]])
inputs = torch.tensor(inputs, dtype=torch.long)
targets = torch.tensor(targets, dtype=torch.long)

class CharRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    def forward(self, x, hidden=None):
        x = self.embed(x)
        out, hidden = self.rnn(x, hidden)
        out = self.fc(out[:, -1, :])
        return out, hidden

model = CharRNN(vocab_size, hidden_size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training
for epoch in range(200):
    idx = random.randint(0, inputs.size(0) - 1)
    x = inputs[idx].unsqueeze(0)
    y = targets[idx].unsqueeze(0)
    output, _ = model(x)
    loss = criterion(output, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Text generation
def generate(start_seq, length=50):
    model.eval()
    seq = [char2idx[ch] for ch in start_seq]
    result = start_seq
    hidden = None
    for _ in range(length):
        x = torch.tensor(seq[-seq_length:], dtype=torch.long).unsqueeze(0)
        out, hidden = model(x, hidden)
        prob = torch.softmax(out, dim=-1).squeeze().detach().numpy()
        idx = np.random.choice(len(prob), p=prob)
        result += idx2char[idx]
        seq.append(idx)
    return result

if __name__ == "__main__":
    print("Sample generated text:")
    print(generate("hello pyth"))
