import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# File Path
DATA_PATH = r"C:\Users\3eunh\OneDrive\Desktop\CSC671 Deep Learning\CSC671-Homework4\mlp_regression_data.csv"


# Load Data
df = pd.read_csv(DATA_PATH)
X = torch.tensor(df['x'].values, dtype=torch.float32).view(-1, 1)
y = torch.tensor(df['y'].values, dtype=torch.float32).view(-1, 1)

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")


# Z-score Standardization
x_mean, x_std = X.mean(), X.std()
y_mean, y_std = y.mean(), y.std()

X_norm = (X - x_mean) / x_std
y_norm = (y - y_mean) / y_std

print(f"\n[Before normalization] x: {X.mean():.2f} +/- {X.std():.2f}")
print(f"[After  normalization] x: {X_norm.mean():.4f} +/- {X_norm.std():.4f}")
print(f"[Before normalization] y: {y.mean():.2f} +/- {y.std():.2f}")
print(f"[After  normalization] y: {y_norm.mean():.4f} +/- {y_norm.std():.4f}")


# Dataset & DataLoader
class RegressionDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# MLP Class
class MLP(nn.Module):
    def __init__(self, hidden1=50, hidden2=25, activation='relu'):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(1, hidden1)        # input -> hidden layer 1
        self.fc2 = nn.Linear(hidden1, hidden2)  # hidden layer 1 -> hidden layer 2
        self.fc3 = nn.Linear(hidden2, 1)        # hidden layer 2 -> output layer
        self.activation = activation

    def forward(self, x):
        if self.activation == 'relu':
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
        elif self.activation == 'sigmoid':
            x = torch.sigmoid(self.fc1(x))
            x = torch.sigmoid(self.fc2(x))
        x = self.fc3(x)
        return x


# Training Function
def train(model, train_loader, optimizer, num_epochs):
    loss_history = []
    model.train()

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = F.mse_loss(y_pred, y_batch)  # MSE Loss
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] | MSE Loss: {avg_loss:.4f}")

    return loss_history


# Prediction & Denormalization
def predict_and_denormalize(model, x_mean, x_std, y_mean, y_std, X_train):
    model.eval()
    with torch.no_grad():
        X_range = torch.arange(
            X_train.min(), X_train.max(), 0.01
        ).view(-1, 1)

        X_range_norm = (X_range - x_mean) / x_std

        y_pred_norm = model(X_range_norm)

        y_pred = y_pred_norm * y_std + y_mean

    return X_range, y_pred


# Plot Functions
def plot_regression(X, y, X_range, y_pred, title="MLP Regression Curve"):
    plt.figure(figsize=(8, 5))
    plt.scatter(X.numpy(), y.numpy(), s=5, alpha=0.5, label='Training Data')
    plt.plot(X_range.numpy(), y_pred.numpy(), color='red', linewidth=2, label='MLP Prediction')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_loss(loss_history, title="Training Loss (MSE)"):
    plt.figure(figsize=(8, 4))
    plt.plot(loss_history, color='blue')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title(title)
    plt.tight_layout()
    plt.show()


# Combination 1 (Best): Adam, ReLU, batch=32, epochs=500, lr=0.001
print("\n" + "="*50)
print("Combination 1 - Adam / ReLU / batch=32 / epoch=500 / lr=0.001")
 
BATCH_SIZE_1  = 32
NUM_EPOCHS_1  = 500
LR_1          = 0.001
HIDDEN1_1     = 50
HIDDEN2_1     = 25
ACTIVATION_1  = 'relu'
 
dataset1     = RegressionDataset(X_norm, y_norm)
loader1      = DataLoader(dataset1, batch_size=BATCH_SIZE_1, shuffle=True)
model1       = MLP(hidden1=HIDDEN1_1, hidden2=HIDDEN2_1, activation=ACTIVATION_1)
optimizer1   = torch.optim.Adam(model1.parameters(), lr=LR_1)
 
loss_history1 = train(model1, loader1, optimizer1, NUM_EPOCHS_1)
X_range1, y_pred1 = predict_and_denormalize(model1, x_mean, x_std, y_mean, y_std, X)
 
plot_regression(X, y, X_range1, y_pred1,
                title="Combination 1")
plot_loss(loss_history1,
          title="Training Loss - Combination 1")


# Combination 2 (Comparison): SGD, Sigmoid, batch=32, epochs=500, lr=0.001
print("\n" + "="*50)
print("Combination 2 - SGD / Sigmoid / batch=32 / epoch=500 / lr=0.001")

BATCH_SIZE_2  = 32
NUM_EPOCHS_2  = 500
LR_2          = 0.001
HIDDEN1_2     = 50
HIDDEN2_2     = 25
ACTIVATION_2  = 'sigmoid'

dataset2     = RegressionDataset(X_norm, y_norm)
loader2      = DataLoader(dataset2, batch_size=BATCH_SIZE_2, shuffle=True)
model2       = MLP(hidden1=HIDDEN1_2, hidden2=HIDDEN2_2, activation=ACTIVATION_2)
optimizer2   = torch.optim.SGD(model2.parameters(), lr=LR_2)

loss_history2 = train(model2, loader2, optimizer2, NUM_EPOCHS_2)
X_range2, y_pred2 = predict_and_denormalize(model2, x_mean, x_std, y_mean, y_std, X)

plot_regression(X, y, X_range2, y_pred2,
                title="Combination 2")
plot_loss(loss_history2,
          title="Training Loss - Combination 2")


# Final Loss Comparison
print("\n" + "="*50)
print("Final MSE Loss Comparison")
print("="*50)
print(f"Combination 1 (Adam/ReLU)    Final loss: {loss_history1[-1]:.4f}")
print(f"Combination 2 (SGD/Sigmoid)  Final loss: {loss_history2[-1]:.4f}")