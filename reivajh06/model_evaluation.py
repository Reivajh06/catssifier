import torch
from torch import nn, optim

LAST_TRAIN_ACCURACY = 0

def train(model, train_loader, criterion_type=nn.CrossEntropyLoss, optimizer_type=optim.Adam, learning_rate=0.001, epochs=10):
    global LAST_TRAIN_ACCURACY

    print("==== Beginning Training ====")
    criterion = criterion_type()
    optimizer = optimizer_type(model.parameters(), lr=learning_rate)

    device = next(model.parameters()).device
    model.train()

    total, correct = 0, 0

    for epoch in range(epochs):
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f'Epoch {epoch + 1}, Loss: {running_loss / len(train_loader)}')

    LAST_TRAIN_ACCURACY =  100 * correct / total

    print("==== Finished Training ==== ")

def test(model, test_loader):
    correct = 0
    total = 0

    device = next(model.parameters()).device
    model.eval()  # dropout/batchnorm must be off when measuring

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'Accuracy: {accuracy}%')

    if LAST_TRAIN_ACCURACY >= 90 and accuracy <= 30:
        print(f"WARNING, THE MODEL SEEMS TO SUFFER OVERFITTING (LAST TRAINING EPOCH ACCURACY {LAST_TRAIN_ACCURACY}, TEST ACCURACY {accuracy})")

    elif LAST_TRAIN_ACCURACY <= 30 and accuracy <= 30:
        print(f"WARNING, THE MODEL SEEMS TO SUFFER UNDERFITTING (LAST TRAINING EPOCH ACCURACY {LAST_TRAIN_ACCURACY}, TEST ACCURACY {accuracy})")

    return accuracy

