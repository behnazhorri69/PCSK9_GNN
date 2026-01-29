import torch

class Config:
    # Paths
    INPUT_PATH = "E:/Finish_Thesis_Result/Model_AI/3-Cleaned_IC50.xlsx"
    OUTPUT_DIR = "E:/MSC/Projects/CNN_Ph/CodeAid/Behnaz/New_Run_dr_office"
    
    # Model hyperparameters
    BATCH_SIZE = 32
    HIDDEN_CHANNELS = 64
    NUM_LAYERS = 4
    LEARNING_RATE = 1e-3
    EPOCHS = 50
    
    # Data split ratios
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Device configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Feature dimensions (will be set dynamically)
    NUM_NODE_FEATURES = None
    NUM_EDGE_FEATURES = None
    NUM_GLOBAL_FEATURES = None