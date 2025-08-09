import torch, torchvision, torchvision.transforms as T
import torch.nn as nn, torch.optim as optim
import numpy as np
import os
from tqdm import tqdm
from model import miniAlexNet
from dataloader import get_dataloader

# ------------------------------------------------------------
# Hyperparameters
# ------------------------------------------------------------
batch_size    = 64
seed          = 0
learning_rate = 0.001
epochs        = 20
device        = "cuda" if torch.cuda.is_available() else "cpu"
optimizer_type= 'sgd' # 'sgd' or 'adam'
dataset = 'CIFAR10' # 'CIFAR10' or 'CIFAR100' or 'MNIST'


def accuracy(model, loader):
    model.eval()
    c=t=0
    with torch.no_grad():
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            c += (model(x).argmax(1)==y).sum().item()
            t += y.size(0)
    return c/t

# ------------------------------------------------------------
# Main Training Loop
# ------------------------------------------------------------
if __name__ == "__main__":
    # Create directory for saving models
    save_dir = "./saved_models"
    os.makedirs(save_dir, exist_ok=True)
    
    # Load data
    num_input_channel, num_classes, trainloader, testloader = get_dataloader(dataset, batch_size, seed)
    
    # Initialize model
    torch.manual_seed(seed)
    model = miniAlexNet(num_classes, num_input_channel).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = (optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
                 if optimizer_type=='sgd'
                 else optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9,0.999)))
    
    train_acc, test_acc = [],[]
    
    print(f"Training on {device} with {dataset} dataset")
    print(f"Epochs: {epochs}, Batch Size: {batch_size}, Learning Rate: {learning_rate}")
    print(f"Optimizer: {optimizer_type}")
    print("-" * 50)
    
    for ep in range(1, epochs+1):
        # ----- Train -----
        model.train()
        for x,y in tqdm(trainloader, desc=f"[Train] Epoch {ep}/{epochs}", leave=False):
            x,y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x),y)
            loss.backward()
            optimizer.step()
        
        # ----- Evaluate -----
        train_accuracy = accuracy(model, trainloader)
        test_accuracy = accuracy(model, testloader)
        train_acc.append(train_accuracy)
        test_acc.append(test_accuracy)
        
        print(f"Epoch {ep}: Train Acc = {train_accuracy:.4f}, Test Acc = {test_accuracy:.4f}")
        
        # ----- Save Model -----
        checkpoint = {
            'epoch': ep,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'dataset': dataset,
            'num_classes': num_classes,
            'num_input_channel': num_input_channel,
        }
        checkpoint_path = os.path.join(save_dir, f'model_epoch_{ep}.pth')
        torch.save(checkpoint, checkpoint_path)
        print(f"  -> Model saved to {checkpoint_path}")
    
    # Save accuracy logs
    np.savetxt("./train_accuracy.csv", np.array(train_acc))
    np.savetxt("./test_accuracy.csv", np.array(test_acc))
    
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Models saved in {save_dir}")
    print(f"Final Test Accuracy: {test_acc[-1]:.4f}")