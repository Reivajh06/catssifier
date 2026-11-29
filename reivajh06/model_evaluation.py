import torch
from torch import nn, optim


def train(model, train_loader, criterion_type=nn.CrossEntropyLoss, optimizer_type=optim.Adam, learning_rate=0.001, epochs=10):
    print("==== Beginning Training ====")
    criterion = criterion_type()
    optimizer = optimizer_type(model.parameters(), lr=learning_rate)

    device = next(model.parameters()).device

    for epoch in range(epochs):
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f'Epoch {epoch + 1}, Loss: {running_loss / len(train_loader)}')

    print("==== Finished Training ==== ")

def test(model, test_loader):
    correct = 0
    total = 0

    device = next(model.parameters()).device

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Accuracy: {100 * correct / total}%')

