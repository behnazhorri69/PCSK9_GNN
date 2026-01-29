import os
import torch
from src.gnn_model import SMILESDataset, EdgeNet, evaluate, plot_true_vs_predicted, plot_residual_histogram
from torch_geometric.loader import DataLoader
import pandas as pd
from config import Config

def main():
    # Load test data
    df = pd.read_excel(Config.INPUT_PATH)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    n_samples = len(df)
    train_end = int(Config.TRAIN_RATIO * n_samples)
    val_end = int((Config.TRAIN_RATIO + Config.VAL_RATIO) * n_samples)
    
    test_df = df.iloc[val_end:]
    test_dataset = SMILESDataset(test_df)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    # Load model
    model = EdgeNet(
        in_channels=Config.NUM_NODE_FEATURES,
        edge_in_channels=Config.NUM_EDGE_FEATURES,
        global_in_channels=Config.NUM_GLOBAL_FEATURES,
        hidden_channels=Config.HIDDEN_CHANNELS,
        num_layers=Config.NUM_LAYERS
    ).to(Config.DEVICE)
    
    model.load_state_dict(torch.load(os.path.join(Config.OUTPUT_DIR, "best_model.pt")))
    
    # Evaluate
    test_loss, test_r2, test_slope, test_intercept, preds, trues = evaluate(
        model, test_loader, Config.DEVICE
    )
    
    print(f"Test MSE: {test_loss:.4f}")
    print(f"Test R2: {test_r2:.4f}")
    print(f"Slope: {test_slope:.4f}")
    print(f"Intercept: {test_intercept:.4f}")
    
    # Plot results
    test_idx = list(range(len(test_df)))
    residuals = preds - trues
    
    # Create plots
    plot_true_vs_predicted(
        trues, preds, Config.OUTPUT_DIR,
        test_idx, dataset_label='Test', color='red'
    )
    
    plot_residual_histogram(
        residuals,
        os.path.join(Config.OUTPUT_DIR, "Histogram_of_Residuals_Test.png")
    )

if __name__ == "__main__":
    main()