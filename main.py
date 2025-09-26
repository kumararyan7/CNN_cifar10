import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_loaders
from model import SimpleCNN
from train import train_model,evaluate_model

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    #Load Data
    trainloader, testloader = get_loaders(batch_size=64)

    #initialize model ,loss optimizer
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),lr=0.001)

    #train
    train_model(model,trainloader,criterion,optimizer,device,epochs=5) 

    #evaluate
    evaluate_model(model,testloader,device)

if __name__== "__main__" :
    main()
