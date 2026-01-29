import os
import argparse
from src.gnn_model import SMILESDataset, EdgeNet, train_one_epoch, evaluate
from torch_geometric.loader import DataLoader
import torch
import pandas as pd
from config import Config

def main():
    parser = argparse.ArgumentParser(description='Train GNN for molecular property prediction')
    parser.add_argument('--input', type=str, default=Config.INPUT_PATH)
    parser.add_argument('--output', type=str, default=Config.OUTPUT_DIR)
    parser.add_argument('--epochs', type=int, default=Config.EPOCHS)
    parser.add_argument('--batch_size', type=int, default=Config.BATCH_SIZE)
    args = parser.parse_args()
    
    # Load data
    df = pd.read_excel(args.input)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # Split data
    n_samples = len(df)
    train_end = int(Config.TRAIN_RATIO * n_samples)
    val_end = int((Config.TRAIN_RATIO + Config.VAL_RATIO) * n_samples)
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    # Create datasets
    train_dataset = SMILESDataset(train_df)
    val_dataset = SMILESDataset(val_df)
    test_dataset = SMILESDataset(test_df)
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Initialize model
    sample_data = train_dataset[0]
    Config.NUM_NODE_FEATURES = sample_data.x.shape[1]
    Config.NUM_EDGE_FEATURES = sample_data.edge_attr.shape[1] if sample_data.edge_attr.shape[0] > 0 else 6
    Config.NUM_GLOBAL_FEATURES = sample_data.u.shape[1]
    
    model = EdgeNet(
        in_channels=Config.NUM_NODE_FEATURES,
        edge_in_channels=Config.NUM_EDGE_FEATURES,
        global_in_channels=Config.NUM_GLOBAL_FEATURES,
        hidden_channels=Config.HIDDEN_CHANNELS,
        num_layers=Config.NUM_LAYERS
    ).to(Config.DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    
    # Training loop
    best_val_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, Config.DEVICE)
        val_loss, val_r2, _, _, _, _ = evaluate(model, val_loader, Config.DEVICE)
        
        print(f"Epoch [{epoch}/{args.epochs}] - "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val R2: {val_r2:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.output, "best_model.pt"))
    
    print("Training completed!")

if __name__ == "__main__":
    main()