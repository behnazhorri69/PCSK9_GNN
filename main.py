import os
import logging
import torch
from torch_geometric.loader import DataLoader
import pandas as pd
from config import Config
from src.gnn_model import (
    SMILESDataset, EdgeNet, train_one_epoch, evaluate,
    plot_true_vs_predicted, plot_residual_histogram, 
    extract_graph_features, williams_plot
)

def setup_logger():
    """Setup logging configuration"""
    logger = logging.getLogger('New_GNN_Model')
    logger.setLevel(logging.DEBUG)
    
    if not logger.hasHandlers():
        # Create handlers
        c_handler = logging.StreamHandler()
        f_handler = logging.FileHandler('gnn_model.log')
        c_handler.setLevel(logging.INFO)
        f_handler.setLevel(logging.DEBUG)
        
        # Create formatters and add to handlers
        c_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        f_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        c_handler.setFormatter(c_format)
        f_handler.setFormatter(f_format)
        
        # Add handlers to the logger
        logger.addHandler(c_handler)
        logger.addHandler(f_handler)
    
    return logger

def main():
    # Setup logger
    logger = setup_logger()
    logger.info("Starting GNN Molecular Property Prediction")
    
    # Check if file exists
    if not os.path.exists(Config.INPUT_PATH):
        logger.error(f"Dataset file not found in {Config.INPUT_PATH}")
        return
    
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)
    
    # Load data from Excel
    df = pd.read_excel(Config.INPUT_PATH)
    logger.info(f"Loaded dataset with {len(df)} samples")
    
    # Shuffle data
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_excel(os.path.join(Config.OUTPUT_DIR, "shuffled_df.xlsx"))
    
    # Split data
    n_samples = len(df)
    train_end = int(Config.TRAIN_RATIO * n_samples)
    val_end = int((Config.TRAIN_RATIO + Config.VAL_RATIO) * n_samples)
    
    train_idx = list(range(0, train_end))
    val_idx = list(range(train_end, val_end))
    test_idx = list(range(val_end, n_samples))
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    logger.info(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}, Test samples: {len(test_df)}")
    
    # Create datasets
    train_dataset = SMILESDataset(train_df)
    val_dataset = SMILESDataset(val_df)
    test_dataset = SMILESDataset(test_df)
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    # Get sample data to see input feature dimensions
    sample_data = train_dataset[0]
    Config.NUM_NODE_FEATURES = sample_data.x.shape[1]
    Config.NUM_EDGE_FEATURES = sample_data.edge_attr.shape[1] if sample_data.edge_attr.shape[0] > 0 else 6
    Config.NUM_GLOBAL_FEATURES = sample_data.u.shape[1]
    
    logger.info(f"Node features: {Config.NUM_NODE_FEATURES}, "
                f"Edge features: {Config.NUM_EDGE_FEATURES}, "
                f"Global features: {Config.NUM_GLOBAL_FEATURES}")
    
    # Define model
    model = EdgeNet(
        in_channels=Config.NUM_NODE_FEATURES,
        edge_in_channels=Config.NUM_EDGE_FEATURES,
        global_in_channels=Config.NUM_GLOBAL_FEATURES,
        hidden_channels=Config.HIDDEN_CHANNELS,
        num_layers=Config.NUM_LAYERS
    ).to(Config.DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    
    # Training
    logger.info("Starting training...")
    epochs = Config.EPOCHS
    best_val_loss = float('inf')
    
    for epoch in range(1, epochs+1):
        train_loss = train_one_epoch(model, train_loader, optimizer, Config.DEVICE)
        val_loss, val_r2, _, _, _, _ = evaluate(model, val_loader, Config.DEVICE)
        
        logger.info(f"Epoch [{epoch}/{epochs}] - "
                    f"Train Loss: {train_loss:.4f}, "
                    f"Val Loss: {val_loss:.4f}, "
                    f"Val R2: {val_r2:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(Config.OUTPUT_DIR, "best_model.pt"))
            logger.info(f"Saved best model at epoch {epoch}")
    
    # Load best model
    model.load_state_dict(torch.load(os.path.join(Config.OUTPUT_DIR, "best_model.pt")))
    
    # Final evaluation on test set
    test_loss, test_r2, test_slope, test_intercept, preds, trues = evaluate(
        model, test_loader, Config.DEVICE
    )
    
    logger.info(f"Test MSE: {test_loss:.4f}, Test R2: {test_r2:.4f}, "
                f"Slope: {test_slope:.4f}, Intercept: {test_intercept:.4f}")
    
    # Calculate residuals
    residuals = preds - trues
    
    # Plot histogram of residuals
    plot_residual_histogram(
        residuals,
        os.path.join(Config.OUTPUT_DIR, "Histogram_of_Residuals_Test.png")
    )
    
    # Generate true vs predicted plot
    plot_true_vs_predicted(
        trues, preds, Config.OUTPUT_DIR,
        test_idx, dataset_label='Test', color='red'
    )
    
    # Extract features for Williams plot
    train_features = extract_graph_features(model, train_loader, Config.DEVICE)
    val_features = extract_graph_features(model, val_loader, Config.DEVICE)
    test_features = extract_graph_features(model, test_loader, Config.DEVICE)
    
    # Get predictions for all datasets
    _, _, _, _, train_pred, train_true = evaluate(model, train_loader, Config.DEVICE)
    _, _, _, _, val_pred, val_true = evaluate(model, val_loader, Config.DEVICE)
    _, _, _, _, test_pred, test_true = evaluate(model, test_loader, Config.DEVICE)
    
    # Create Williams plot
    williams_plot(
        train_features, val_features, test_features,
        train_pred, val_pred, test_pred,
        train_true, val_true, test_true,
        train_idx, val_idx, test_idx,
        Config.OUTPUT_DIR
    )
    
    logger.info("The code has completed successfully!")
    
    # Save results to Excel
    results_df = pd.DataFrame({
        'Test_Loss': [test_loss],
        'Test_R2': [test_r2],
        'Test_Slope': [test_slope],
        'Test_Intercept': [test_intercept]
    })
    results_df.to_excel(os.path.join(Config.OUTPUT_DIR, "final_results.xlsx"), index=False)

if __name__ == "__main__":
    main()