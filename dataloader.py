import torch, torchvision, torchvision.transforms as T

# ------------------------------------------------------------
# Dataloader
# ------------------------------------------------------------
def get_dataloader(dataset, batch_size, seed=0):
    if dataset == 'CIFAR10':
        num_classes = 10
        num_input_channel = 3
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.247 ,0.243 ,0.261 ))
        ])
        trainset = torchvision.datasets.CIFAR10("./data", True , tfm, download=True)
        testset  = torchvision.datasets.CIFAR10("./data", False, tfm, download=True)

    elif dataset == 'CIFAR100':
        num_classes = 100
        num_input_channel = 3
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        trainset = torchvision.datasets.CIFAR100("./data", True , tfm, download=True)
        testset  = torchvision.datasets.CIFAR100("./data", False, tfm, download=True)

    elif dataset == 'MNIST':
        num_classes = 10
        num_input_channel = 1
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize((0.1307,), (0.3081,))
        ])
        trainset = torchvision.datasets.MNIST("./data", True , tfm, download=True)
        testset  = torchvision.datasets.MNIST("./data", False, tfm, download=True)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader  = torch.utils.data.DataLoader(testset , batch_size=batch_size, shuffle=False)
    return num_input_channel, num_classes, trainloader, testloader
