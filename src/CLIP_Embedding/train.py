import argparse
import torch
from torchvision import models
from .model import BYOL, byol_loss
from .data import ColonyDataset, get_augmentation, get_base_transform
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import csv
import json
from datetime import datetime
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def get_encoder():
    resnet = models.resnet18(pretrained=True)
    resnet.fc = torch.nn.Identity()  # remove classifier
    return resnet



def embedding_stats(embeddings):
    """
    Compute mean, std, and norm of a batch of embeddings.
    embeddings: Tensor of shape (B, D)
    """
    mean = embeddings.mean().item()
    std = embeddings.std().item()
    norm_mean = embeddings.norm(dim=1).mean().item()
    norm_std = embeddings.norm(dim=1).std().item()
    return mean, std, norm_mean, norm_std


def visualize_embeddings(model, dataset, device, n_samples=500, epoch=0, out_dir="embedding_vis"):
    """
    Sample embeddings and visualize with t-SNE
    """
    import random
    os.makedirs(out_dir, exist_ok=True)

    indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
    imgs = torch.stack([dataset[i] for i in indices]).to(device)  # shape (B, 3, H, W)
    
    model.eval()
    with torch.no_grad():
        embeddings = model.encoder(imgs)  # shape (B, D)
        embeddings = embeddings.cpu().numpy()

    tsne = TSNE(n_components=2, random_state=42)
    tsne_emb = tsne.fit_transform(embeddings)

    plt.figure(figsize=(6,6))
    plt.scatter(tsne_emb[:,0], tsne_emb[:,1], s=5, alpha=0.7)
    plt.title(f"t-SNE of BYOL embeddings | Epoch {epoch}")
    plt.savefig(os.path.join(out_dir, f"tsne_epoch{epoch}.png"))
    plt.close()
    model.train()

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- Results folder ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(args.result_dir, timestamp)
    os.makedirs(results_dir, exist_ok=True)

    # Save configuration
    with open(os.path.join(results_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    # --- Model and optimizer ---
    encoder = get_encoder()
    model = BYOL(encoder).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --- Dataset & loader ---
    augmentation = get_augmentation(image_size=32)
    dataset = ColonyDataset(args.data_dir, transform=get_base_transform(32))
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers)

    best_loss = float("inf")
    history = []

    # --- Training loop ---
    from tqdm import tqdm
    for epoch in range(args.epochs):
        epoch_loss = 0
        print(f"Running epoch {epoch+1}/{args.epochs}")
        for imgs in tqdm(loader):
            # imgs is already a tensor batch: (B, 3, H, W)
            img1 = torch.stack([augmentation(transforms.ToPILImage()(img)) for img in imgs]).to(device)
            img2 = torch.stack([augmentation(transforms.ToPILImage()(img)) for img in imgs]).to(device)

            p1, z2, p2, z1 = model(img1, img2)
            loss = byol_loss(p1, z2) + byol_loss(p2, z1)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model._update_target(tau=args.tau)

            epoch_loss += loss.item()
        
        if (epoch + 1) % 5 == 0:  # every 5 epochs
            visualize_embeddings(model, dataset, device, n_samples=500, epoch=epoch+1)
        with torch.no_grad():
            mean, std, norm_mean, norm_std = embedding_stats(z1)
            print(f"Embeddings stats | mean: {mean:.3f}, std: {std:.3f}, norm_mean: {norm_mean:.3f}, norm_std: {norm_std:.3f}")

        avg_loss = epoch_loss / len(loader)
        history.append({"epoch": epoch + 1, "loss": avg_loss})
        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(results_dir, "best_model.pt"))

    # Save last model
    torch.save(model.state_dict(), os.path.join(results_dir, "last_model.pt"))

    # Save CSV
    csv_path = os.path.join(results_dir, "training_log.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss"])
        writer.writeheader()
        writer.writerows(history)

    print(f"Training done. Models, logs, and config saved in {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BYOL on colony images")
    parser.add_argument("--data_dir", type=str, default="/work3/s203557/crop_dataset/Cropped_colonies/all_crops", help="Path to colony images")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--tau", type=float, default=0.996, help="EMA update factor for target encoder")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--result_dir", type=str, default="results/BYOL_clustering/", help="Path to results")

    args = parser.parse_args()

    train(args)
