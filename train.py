import torch

def train_model(model,trainloader,criterion,optimizer,device,epochs=5):
    model.to(device)
    for epoch in range (epochs):
        running_loss = 0.0
        for images , labels in trainloader:
            images,labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs,labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs},Loss: {running_loss/len(trainloader):4f}")

def evaluate_model(model,testloader,device):
    model.to(device)
    model.eval()
    correct , total =0,0
    with torch.no_grad():
        for images ,labels in testloader:
            images, labels = images.to(device),labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs,1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100* correct/total
    print(f"Accuracy on test set :{accuracy:2f}%")
    return accuracy