import torch, torchvision, torchvision.transforms as T
import torch.nn as nn
import numpy as np
import os
from tqdm import tqdm
import argparse
from model import miniAlexNet
import torch.nn.functional as F
from dataloader import get_dataloader

# ------------------------------------------------------------
# Reconstruction Methods
# ------------------------------------------------------------
def generate_topk_recons_batched(U, S, Vh):
    r_max = S.shape[0]
    recons = []
    for k in range(1, r_max + 1):
        W_k = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k, :]
        recons.append(W_k)
    return torch.stack(recons)

def generate_js_recons_batched(U, S, Vh, full_mode):
    r_max = S.shape[0]
    recons = []
    n = torch.tensor(U.shape[0], dtype=S.dtype, device=S.device)
    sqrt_n = torch.sqrt(n)

    for k in range(1, r_max + 1):
        if k == r_max:
            W_k = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k, :]
            recons.append(W_k)
            continue

        U_k, S_k, Vh_k = U[:, :k], S[:k], Vh[:k, :]
        H = U_k * (S_k / sqrt_n).reshape(1, -1)

        p = H.shape[0]
        e = torch.ones(p, 1, dtype=S.dtype, device=S.device)
        M = (e @ (e.T @ H)) / p
        R = H - M

        if R.numel() - k <= 0:
            nu2 = 0
        else:
            nu2 = (R ** 2).sum() / (R.numel() - k)

        try:
            C = torch.eye(k, dtype=S.dtype, device=S.device) - nu2 * torch.linalg.inv(R.T @ R)
        except torch.linalg.LinAlgError:
            C = torch.eye(k, dtype=S.dtype, device=S.device)

        Hj = H @ C + M @ (torch.eye(k, dtype=S.dtype, device=S.device) - C)
        Uj, _, _ = torch.linalg.svd(Hj, full_matrices=False)

        if full_mode:
            sigma_js = torch.sqrt(torch.clamp(S_k ** 2 - n * nu2, min=0))
            W_k = Uj[:, :k] @ torch.diag(sigma_js) @ Vh_k
        else: # vec_mode
            W_k = Uj[:, :k] @ torch.diag(S_k) @ Vh_k
        recons.append(W_k)

    return torch.stack(recons)

def generate_new_method(U, S, Vh):
    # TODO: Implement your new method here
    # Currently set to same as topk
    r_max = S.shape[0]
    recons = []
    for k in range(1, r_max + 1):
        W_k = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k, :]
        recons.append(W_k)
    return torch.stack(recons)


# ------------------------------------------------------------
# Main Reconstruction Function
# ------------------------------------------------------------
def reconstruct_epoch(model_path, epoch, device='cuda', batch_size=64, 
                     recon_layers=['fc1', 'fc2'], methods=['raw', 'vec', 'full', 'new']):
    """
    Perform reconstruction for a specific epoch model
    
    Args:
        model_path: Path to saved model
        epoch: Epoch number
        device: Device to use
        batch_size: Batch size for evaluation
        recon_layers: List of layers to reconstruct (e.g., ['fc1'], ['fc1', 'fc2'], ['fc1', 'fc2', 'fc3'])
        methods: List of reconstruction methods to use
    """
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    dataset = checkpoint['dataset']
    num_classes = checkpoint['num_classes']
    num_input_channel = checkpoint['num_input_channel']
    
    # Create model and load weights
    model = miniAlexNet(num_classes, num_input_channel).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Get test loader
    _, _, _, testloader = get_dataloader(dataset, batch_size, seed=0)
    
    # FC layer indices and max ranks
    fc_indices = {"fc1": 0, "fc2": 2, "fc3": 4}
    max_rank = {n: min(model.classifier[i].weight.shape) for n, i in fc_indices.items()}
    
    # Create layer string for file naming
    layer_str = ''.join(recon_layers)
    
    print(f"\n[Reconstruction] Epoch {epoch}")
    print(f"Dataset: {dataset}, Device: {device}")
    print(f"Reconstructing layers: {recon_layers}")
    print(f"Using methods: {methods}")
    print(f"Max ranks - fc1: {max_rank['fc1']}, fc2: {max_rank['fc2']}, fc3: {max_rank['fc3']}")
    
    # Get original weights and biases
    original_weights = {name: model.classifier[fc_indices[name]].weight.data.clone() 
                       for name in fc_indices.keys()}
    original_biases = {name: model.classifier[fc_indices[name]].bias.data.clone() 
                      for name in fc_indices.keys()}
    
    # Perform SVD only on layers to be reconstructed
    svd_results = {}
    for name in recon_layers:
        svd_results[name] = torch.linalg.svd(original_weights[name], full_matrices=False)
    
    # Define reconstruction methods
    method_definitions = {
        'raw': lambda u, s, v: generate_topk_recons_batched(u, s, v),
        'vec': lambda u, s, v: generate_js_recons_batched(u, s, v, full_mode=False),
        'full': lambda u, s, v: generate_js_recons_batched(u, s, v, full_mode=True),
        'new': lambda u, s, v: generate_new_method(u, s, v),
    }
    
    results = {}
    
    with torch.no_grad():
        for method_name in methods:
            if method_name not in method_definitions:
                print(f"Warning: Unknown method {method_name}, skipping...")
                continue
                
            recon_func = method_definitions[method_name]
            print(f"  - Evaluating method: {method_name}")
            
            # Create weight stacks for reconstructed layers
            W_stacks = {}
            max_k_values = []
            
            for name in recon_layers:
                U, S, Vh = svd_results[name]
                r_max_layer = max_rank[name]
                W_stacks[name] = recon_func(U[:,:r_max_layer], S[:r_max_layer], Vh[:r_max_layer,:])
                max_k_values.append(r_max_layer)
            
            # Determine the maximum k for this reconstruction
            max_k_loop = min(max_k_values)
            
            # Pad weight stacks to uniform size if needed
            for name in recon_layers:
                if W_stacks[name].shape[0] > max_k_loop:
                    W_stacks[name] = W_stacks[name][:max_k_loop]
                elif W_stacks[name].shape[0] < max_k_loop:
                    pad_size = max_k_loop - W_stacks[name].shape[0]
                    last_slice = W_stacks[name][-1, :, :].unsqueeze(0)
                    W_stacks[name] = torch.cat([W_stacks[name], last_slice.expand(pad_size, -1, -1)], dim=0)
            
            # Evaluate all ranks
            total_correct_per_rank = torch.zeros(max_k_loop, device=device)
            total_samples = 0
            
            for x, y in tqdm(testloader, desc=f"    Testing {method_name}", leave=False):
                x, y = x.to(device), y.to(device)
                total_samples += y.size(0)
                
                # Forward pass
                features = model.features(x)
                flat_features = torch.flatten(features, 1)
                
                # Process through FC layers
                if 'fc1' in recon_layers:
                    # FC1 with reconstruction
                    out1 = torch.einsum('bi,koi->kbo', flat_features, W_stacks['fc1']) + original_biases['fc1']
                    act1 = torch.nn.functional.relu(out1)
                else:
                    # FC1 with original weights
                    out1 = flat_features @ original_weights['fc1'].T + original_biases['fc1']
                    act1 = torch.nn.functional.relu(out1)
                    # Expand to match rank dimension if needed
                    act1 = act1.unsqueeze(0).expand(max_k_loop, -1, -1)
                
                if 'fc2' in recon_layers:
                    # FC2 with reconstruction
                    out2 = torch.einsum('kbi,koi->kbo', act1, W_stacks['fc2']) + original_biases['fc2']
                    act2 = torch.nn.functional.relu(out2)
                else:
                    # FC2 with original weights
                    if act1.dim() == 3:  # If act1 has rank dimension
                        # Use original weights for all ranks
                        out2 = torch.einsum('kbi,oi->kbo', act1, original_weights['fc2']) + original_biases['fc2']
                    else:
                        out2 = act1 @ original_weights['fc2'].T + original_biases['fc2']
                        out2 = out2.unsqueeze(0).expand(max_k_loop, -1, -1)
                    act2 = torch.nn.functional.relu(out2)
                
                if 'fc3' in recon_layers:
                    # FC3 with reconstruction
                    final_logits = torch.einsum('kbi,koi->kbo', act2, W_stacks['fc3']) + original_biases['fc3']
                else:
                    # FC3 with original weights
                    if act2.dim() == 3:  # If act2 has rank dimension
                        final_logits = torch.einsum('kbi,oi->kbo', act2, original_weights['fc3']) + original_biases['fc3']
                    else:
                        final_logits = act2 @ original_weights['fc3'].T + original_biases['fc3']
                        final_logits = final_logits.unsqueeze(0).expand(max_k_loop, -1, -1)
                
                # Accuracy
                preds = final_logits.argmax(dim=-1)
                total_correct_per_rank += (preds == y.unsqueeze(0)).sum(dim=1)
            
            # Calculate final accuracies
            accuracies = (total_correct_per_rank / total_samples).cpu().numpy()
            results[method_name] = accuracies
            
            # Save results
            file_tag = {'raw': 'acc', 'vec': 'vec', 'full': 'full', 'new': 'new'}[method_name]
            os.makedirs('./results', exist_ok=True)
            np.savetxt(f"./results/recon_{layer_str}_{file_tag}_epoch{epoch}.csv", accuracies)
            np.savetxt(f"./results/recon_{layer_str}_{file_tag}_norm_epoch{epoch}.csv", accuracies / accuracies[-1])
    
    return results

# ------------------------------------------------------------
# Main Script
# ------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Perform SVD reconstruction on saved models')
    parser.add_argument('--model_dir', type=str, default='./saved_models', 
                        help='Directory containing saved models')
    parser.add_argument('--epochs', type=int, nargs='+', default=None,
                        help='Specific epochs to reconstruct (e.g., 1 3 5). If not specified, all epochs are processed.')
    parser.add_argument('--device', type=str, default='cuda', 
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for evaluation')
    parser.add_argument('--layers', type=str, nargs='+', default=['fc1', 'fc2'],
                        help='Layers to reconstruct (e.g., fc1 fc2 fc3)')
    parser.add_argument('--methods', type=str, nargs='+', default=['raw', 'vec', 'full', 'new'],
                        help='Reconstruction methods to use')
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    
    # Validate layer names
    valid_layers = ['fc1', 'fc2', 'fc3']
    for layer in args.layers:
        if layer not in valid_layers:
            print(f"Error: Invalid layer name '{layer}'. Valid options are: {valid_layers}")
            exit(1)
    
    # Find all saved model files
    model_files = sorted([f for f in os.listdir(args.model_dir) if f.endswith('.pth')])
    
    if not model_files:
        print(f"No model files found in {args.model_dir}")
        exit(1)
    
    # Determine which epochs to process
    if args.epochs:
        epochs_to_process = args.epochs
    else:
        # Extract epoch numbers from filenames
        epochs_to_process = []
        for f in model_files:
            if 'epoch_' in f:
                epoch_num = int(f.split('epoch_')[1].split('.pth')[0])
                epochs_to_process.append(epoch_num)
        epochs_to_process = sorted(epochs_to_process)
    
    print(f"Found {len(model_files)} model files")
    print(f"Will process epochs: {epochs_to_process}")
    print(f"Reconstruction layers: {args.layers}")
    print(f"Reconstruction methods: {args.methods}")
    print("-" * 50)
    
    # Process each epoch
    all_results = {}
    for epoch in epochs_to_process:
        model_path = os.path.join(args.model_dir, f'model_epoch_{epoch}.pth')
        if os.path.exists(model_path):
            results = reconstruct_epoch(model_path, epoch, device, args.batch_size, 
                                      args.layers, args.methods)
            all_results[epoch] = results
        else:
            print(f"Warning: Model file for epoch {epoch} not found")
    
    print("\n" + "="*50)
    print("Reconstruction completed!")
    print(f"Results saved as recon_*.csv files")