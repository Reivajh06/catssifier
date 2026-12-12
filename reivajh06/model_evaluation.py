import torch
from torch import nn, optim

LAST_TRAIN_ACCURACY = 0

def classify(model, images, device):
    model.eval()

    if images.ndim == 3:
        images = images.unsqueeze(0)

    with torch.no_grad():
        images = images.to(device)
        outputs = model(images)
        index = outputs.argmax(dim=1).item()

    return model.get_classes()[index] if model.get_classes() is not None else index

def train(model, train_loader, criterion_type=nn.CrossEntropyLoss, optimizer_type=optim.Adam, learning_rate=0.001, epochs=10, on_epoch_end=None):
    global LAST_TRAIN_ACCURACY

    if epochs < 1:
        raise ValueError("epochs must be at least 1")

    print(f"[TRAIN] TRAINING MODEL {model.get_name()}")
    criterion = criterion_type()
    optimizer = optimizer_type(model.parameters(), lr=learning_rate)

    device = next(model.parameters()).device
    model.train()

    for epoch in range(epochs):
        model.train()
        total, correct = 0, 0
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * (1 if getattr(criterion, "reduction", "mean") == "sum" else labels.size(0))

        if total == 0:
            raise ValueError("The training loader contains no samples")

        epoch_loss = running_loss / total
        LAST_TRAIN_ACCURACY = 100 * correct / total
        print(f'[TRAIN] Epoch {epoch + 1}, Loss: {epoch_loss}, Accuracy: {LAST_TRAIN_ACCURACY}%')

        if on_epoch_end is not None:
            on_epoch_end({"epoch": epoch + 1, "train_loss": epoch_loss, "train_accuracy": LAST_TRAIN_ACCURACY})

    print("[TRAIN] FINISHED")

def test(model, test_loader, on_batch_end=None):
    correct = 0
    total = 0

    print(f"[TEST] TESTING MODEL {model.get_name()}")

    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if on_batch_end is not None:
                on_batch_end(outputs, labels)

    if total == 0:
        raise ValueError("The test loader contains no samples")

    accuracy = 100 * correct / total
    print(f'[TEST] Accuracy: {accuracy}%')

    if LAST_TRAIN_ACCURACY >= 90 and accuracy <= 30:
        print(f"[TEST] WARNING, THE MODEL SEEMS TO SUFFER OVERFITTING (LAST TRAINING EPOCH ACCURACY {LAST_TRAIN_ACCURACY}, TEST ACCURACY {accuracy})")

    elif LAST_TRAIN_ACCURACY <= 30 and accuracy <= 30:
        print(f"[TEST] WARNING, THE MODEL SEEMS TO SUFFER UNDERFITTING (LAST TRAINING EPOCH ACCURACY {LAST_TRAIN_ACCURACY}, TEST ACCURACY {accuracy})")

    return accuracy

