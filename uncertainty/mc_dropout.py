import torch
import torch.nn as nn
import numpy as np

class MCDropoutNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2), # Dropout layer
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

class MCDropoutManager:
    def __init__(self, input_dim):
        self.model = MCDropoutNet(input_dim)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.criterion = nn.MSELoss()

    def train(self, X_train, y_train, epochs=20):
        self.model.train()
        X = torch.FloatTensor(X_train)
        y = torch.FloatTensor(y_train).view(-1, 1)
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            out = self.model(X)
            loss = self.criterion(out, y)
            loss.backward()
            self.optimizer.step()

    def predict_probabilistic(self, X_test, n_passes=100):
        # Key: model remains in train mode for dropout
        self.model.train() 
        X = torch.FloatTensor(X_test)
        
        preds = []
        with torch.no_grad():
            for _ in range(n_passes):
                preds.append(self.model(X).numpy())
                
        preds = np.concatenate(preds, axis=1)
        mean = preds.mean(axis=1)
        std = preds.std(axis=1)
        
        return mean, mean - 1.96 * std, mean + 1.96 * std
