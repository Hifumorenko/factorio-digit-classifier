import struct

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

class NeuralNet(nn.Module):
    def __init__(self, input_size=64, hidden=10, num_classes=10):
        super().__init__()

        self.fc1 = nn.Linear(input_size, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, num_classes, bias=False)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x
    
class CustomMNIST(Dataset):
    def __init__(self, images_file, labels_file):
        self.images = self.load_idx3_ubyte(images_file)
        self.labels = self.load_idx1_ubyte(labels_file)

    def load_idx3_ubyte(self, filename):
        with open(filename, 'rb') as f:
            magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
            data = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)
        return data

    def load_idx1_ubyte(self, filename):
        with open(filename, 'rb') as f:
            magic, num = struct.unpack(">II", f.read(8))
            data = np.frombuffer(f.read(), dtype=np.uint8)
        return data

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32) / 255.0
        img = torch.tensor(img).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label

def main():
    # Load dataset
    train_dataset = CustomMNIST("./output/train-images_8x8.idx3-ubyte", "./mnist/train-labels.idx1-ubyte")
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    test_dataset  = CustomMNIST("./output/t10k-images_8x8.idx3-ubyte", "./mnist/t10k-labels.idx1-ubyte")
    test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # Train
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeuralNet().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 5

    def train() -> float:
        running_loss = 0.0

        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        return running_loss

    def evaluate() -> tuple[int, int]:
        correct = 0
        total = 0
        
        model.eval()
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        return correct, total

    correct, total = evaluate()
    print(f"Epoch 0, Test Accuracy: {correct}/{total} ({100*correct/total:.2f}%)")

    for epoch in range(num_epochs):
        running_loss = train()
        correct, total = evaluate()
        
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader):.4f}, "
            f"Test Accuracy: {correct}/{total} ({100*correct/total:.2f}%)")

    torch.save(model.state_dict(), "./output/mlp_8x8_mnist.pth")

    print("Training complete")

if __name__ == '__main__':
    main()