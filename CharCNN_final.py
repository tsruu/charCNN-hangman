import torch
import torch.nn as nn
import torch.nn.functional as F

class CharCNN(nn.Module):
    def __init__(self, emb_dim=64, hidden_dim=1024, dropout_p=0.3, max_len=40):
        super().__init__()

        self.embedding = nn.Embedding(264, emb_dim, padding_idx=263)
        self.dropout = nn.Dropout(dropout_p)

        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, emb_dim))

        self.conv_stack = nn.Sequential(
            nn.Conv1d(emb_dim, 256, kernel_size=3, padding=1),  # 128 * 2
            nn.BatchNorm1d(256),
            nn.GLU(dim=1),  # → 128

            nn.Conv1d(128, 512, kernel_size=3, padding=1),      # 256 * 2
            nn.BatchNorm1d(512),
            nn.GLU(dim=1),  # → 256

            nn.Conv1d(256, 768, kernel_size=3, padding=1),      # 384 * 2
            nn.BatchNorm1d(768),
            nn.GLU(dim=1),  # → 384

            nn.Conv1d(384, 1024, kernel_size=3, padding=1),     # 512 * 2
            nn.BatchNorm1d(1024),
            nn.GLU(dim=1),  # → 512

            nn.Conv1d(512, 1536, kernel_size=3, padding=1),     # 768 * 2
            nn.BatchNorm1d(1536),
            nn.GLU(dim=1),  # → 768
        )

        self.attn_proj = nn.Conv1d(768, 1, kernel_size=1)

        self.fc1 = nn.Linear(768 + 26, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.norm2 = nn.LayerNorm(hidden_dim // 2)

        self.out = nn.Linear(hidden_dim // 2, 26)

    def forward(self, x):
        word = x[:, :40].long()
        wrong_mask = x[:, 40:].float()

        emb = self.embedding(word)                # (batch, 40, emb_dim)
        emb = emb + self.pos_embedding            # (batch, 40, emb_dim)

        x = emb.transpose(1, 2)                   # (batch, emb_dim, 40)
        x = self.conv_stack(x)                    # (batch, 768, 40)

        attn_weights = torch.softmax(self.attn_proj(x), dim=2)  # (batch, 1, 40)
        x = (x * attn_weights).sum(dim=2)                       # (batch, 768)

        x = torch.cat([x, wrong_mask], dim=1)                   # (batch, 768 + 26)

        x = F.relu(self.norm1(self.fc1(x)))
        x = self.dropout(x)

        x = F.relu(self.norm2(self.fc2(x)))
        x = self.dropout(x)

        return self.out(x)

if __name__ == "__main__":
    model = CharCNN()
    #num of parameters
    print(sum(p.numel() for p in model.parameters()))
