python
"""
GNN Molecular Property Prediction Package

Main module containing:
- SMILESDataset: Dataset class for molecular graphs
- EdgeNet: GNN model with edge attributes
- Featurization functions for atoms and bonds
- Training and evaluation utilities
- Visualization functions for results analysis
"""

__all__ = [
    'SMILESDataset',
    'EdgeNet',
    'featurize_atom',
    'featurize_bond',
    'get_global_features',
    'train_one_epoch',
    'evaluate',
    'plot_true_vs_predicted',
    'plot_residual_histogram',
    'extract_graph_features',
    'williams_plot',
]
import os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import NNConv, global_max_pool
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error
from scipy import stats
import plotly.graph_objects as go
import plotly.io as pio
import statsmodels.api as sm

# Create logger for this module
logger = logging.getLogger('New_GNN_Model')

# ------------------------------
# 1. Data Featurization Functions
# ------------------------------
def featurize_atom(atom):
    """Extract feature vector for one atom."""
    features = []
    # (1) Atomic number (one-hot or integer)
    features.append(atom.GetAtomicNum())
    # (2) Degree
    features.append(atom.GetDegree())
    # (3) Formal charge
    features.append(atom.GetFormalCharge())
    # (4) Hybridization
    hybridization = atom.GetHybridization()
    # Create a simple one-hot encoding for some common hybridizations:
    # [SP, SP2, SP3, OTHER]
    hybrid_map = {
        Chem.rdchem.HybridizationType.SP: [1, 0, 0, 0],
        Chem.rdchem.HybridizationType.SP2: [0, 1, 0, 0],
        Chem.rdchem.HybridizationType.SP3: [0, 0, 1, 0]
    }
    if hybridization in hybrid_map:
        features.extend(hybrid_map[hybridization])
    else:
        features.extend([0, 0, 0, 1])
    # (5) Is aromatic
    features.append(atom.GetIsAromatic())
    # Add more features as needed...

    return features

def featurize_bond(bond):
    """
    Returns a list of bond features, including bond type, conjugation, ring membership.
    """
    bt = bond.GetBondType()
    bond_type = [
        1 if bt == Chem.rdchem.BondType.SINGLE else 0,
        1 if bt == Chem.rdchem.BondType.DOUBLE else 0,
        1 if bt == Chem.rdchem.BondType.TRIPLE else 0,
        1 if bt == Chem.rdchem.BondType.AROMATIC else 0
    ]
    return bond_type + [
        1 if bond.GetIsConjugated() else 0,
        1 if bond.IsInRing() else 0
    ]

def get_global_features(mol):
    """Extract global features for the molecule such as MW, LogP, etc."""
    mw = Descriptors.MolWt(mol)
    tpsa = Descriptors.TPSA(mol)
    num_rings = Chem.rdMolDescriptors.CalcNumRings(mol)
    logp = Descriptors.MolLogP(mol)
    
    return [mw, tpsa, num_rings, logp]

# ------------------------------
# 2. Custom PyTorch Geometric Dataset
# ------------------------------
class SMILESDataset(Dataset):
    def __init__(self, dataframe, transform=None, pre_transform=None):
        """
        dataframe: pandas DataFrame containing 'SMILES' and 'pAffinity' columns.
        """
        self.dataframe = dataframe.reset_index(drop=True)
        super().__init__(None, transform, pre_transform)

    def len(self):
        return len(self.dataframe)

    def get(self, idx):
        smiles = self.dataframe.loc[idx, 'SMILES']
        y_value = self.dataframe.loc[idx, 'pAffinity']

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # In case of invalid SMILES, return an empty Data object
            return Data()

        # Add Hs for a better atom environment (optional)
        mol = Chem.AddHs(mol)

        # Atom features
        atom_features_list = []
        for atom in mol.GetAtoms():
            atom_features_list.append(featurize_atom(atom))
        x = torch.tensor(atom_features_list, dtype=torch.float)

        # Edge (bond) features
        edge_indices = []
        edge_features = []
        for bond in mol.GetBonds():
            start = bond.GetBeginAtomIdx()
            end = bond.GetEndAtomIdx()

            bond_feature = featurize_bond(bond)

            edge_indices.append([start, end])
            edge_indices.append([end, start])
            edge_features.append(bond_feature)
            edge_features.append(bond_feature)

        if len(edge_indices) > 0:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_features, dtype=torch.float)
        else:
            # Molecules with no bonds
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 6), dtype=torch.float)

        # Global features
        global_feat = get_global_features(mol)
        u = torch.tensor(global_feat, dtype=torch.float).view(1, -1)  # shape [1, num_global_features]

        y = torch.tensor([y_value], dtype=torch.float)

        data = Data(x=x,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=y)

        # Attach global features
        data.u = u  # shape [1, c]

        return data

# ------------------------------
# 3. Define the GNN Model
# ------------------------------
class EdgeNet(nn.Module):
    """
    A simple GNN model that incorporates edge attributes via a learned transformation (NNConv).
    """
    def __init__(self, in_channels, edge_in_channels, global_in_channels,
                 hidden_channels=64, num_layers=4):
        super(EdgeNet, self).__init__()

        # We'll build a small feedforward that processes edge attributes
        self.edge_nn = nn.Sequential(
            nn.Linear(edge_in_channels, 128),
            nn.ReLU(),
            nn.Linear(128, in_channels * hidden_channels)
        )

        # GNN Layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        self.convs.append(NNConv(in_channels, hidden_channels, self.edge_nn))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 1):
            # Need a new instance of edge_nn for each layer or a universal approach
            edge_nn = nn.Sequential(
                nn.Linear(edge_in_channels, 128),
                nn.ReLU(),
                nn.Linear(128, hidden_channels * hidden_channels)
            )
            self.convs.append(NNConv(hidden_channels, hidden_channels, edge_nn))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Final linear layers after pooling
        # We incorporate global features by concatenating them after the pooling step
        self.post_pool = nn.Sequential(
            nn.Linear(hidden_channels + global_in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 1)  # output 1 for regression
        )

    def forward(self, x, edge_index, edge_attr, batch, u):
        # x: [num_nodes, in_channels]
        # edge_index: [2, num_edges]
        # edge_attr: [num_edges, edge_in_channels]
        # u: [num_graphs, global_in_channels] but used after pooling

        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = F.relu(x)

        # global pooling
        x = global_max_pool(x, batch)  # [num_graphs, hidden_channels]

        # concat with global features
        # u has shape [num_graphs, global_in_channels], so matching dimension
        x = torch.cat([x, u], dim=-1)

        # final FFN
        out = self.post_pool(x)
        return out.view(-1)

# ------------------------------
# 4. Training and Evaluation
# ------------------------------
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0

    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_attr, data.batch, data.u)
        loss = F.mse_loss(out, data.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    preds = []
    trues = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.edge_attr, data.batch, data.u)
            loss = F.mse_loss(out, data.y.view(-1))
            total_loss += loss.item() * data.num_graphs
            preds.append(out.cpu().numpy())
            trues.append(data.y.view(-1).cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    # Compute R², slope, intercept
    r2 = r2_score(trues, preds)
    slope, intercept, r_value, p_value, std_err = stats.linregress(trues, preds)
    return avg_loss, r2, slope, intercept, preds, trues

# ------------------------------
# 5. Visualization Functions
# ------------------------------
def plot_residuals_vs_predicted(preds, trues, idx, output_dir):
    residuals = trues - preds
    std_residuals = np.std(residuals)
    plt.figure(figsize=(6, 5))
    plt.scatter(preds, residuals, alpha=0.7)
    for i in range(len(preds)):
        if residuals[i] > 3*std_residuals or residuals[i] < -3*std_residuals:
            plt.annotate(idx[i], (preds[i], residuals[i]), textcoords="offset points", xytext=(5,5), ha='center', fontsize = 12)
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel('Predicted')
    plt.ylabel('Residuals')
    plt.title('Residuals vs. Predicted')
    plt.savefig(os.path.join(output_dir, "Residuals_vs_Predicted.png"), dpi=300)
    plt.show()

def normal_probability_plot(preds, trues, output_dir):
    residuals = trues - preds
    plt.figure(figsize=(6,5))
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title('Normal Probability Plot of Residuals')
    plt.savefig(os.path.join(output_dir, "NPP.png"), dpi=300)
    plt.show()

def compute_hat_matrix_approx(features, preds, trues):
    """
    Approximate the Hat matrix diagonal by using features in a linear sense.
    features: N x D (where N is the number of samples, D is dimension).
    Returns the approximate leverage for each sample (diagonal of the Hat matrix).
    """
    X = np.array(features)
    n_vars = X.shape[0]
    n_samples = X.shape[1]
    
    XtX = X.T @ X
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
    H = X @ XtX_inv @ X.T
    leverages = np.diag(H)
    critical_leverages = 3 * (n_vars + 1) / n_samples
    
    residuals = trues - preds
    std_resid = (residuals - np.mean(residuals)) / (np.std(residuals) + 1e-9)
    
    plt.figure(figsize=(6,5))
    plt.scatter(leverages, std_resid, alpha=0.6)
    plt.axhline(y=3, color='r', linestyle='--', label='±3 Std Dev Limit')
    plt.axhline(y=-3, color='r', linestyle='--')
    plt.axvline(x=critical_leverages, color='g', linestyle='--', label='Leverage Limit')
    plt.xlabel('Leverage')
    plt.ylabel('Standardized Residuals')
    plt.title('Williams Plot')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    return leverages

def williams_plot(train, val, test, train_pred, val_pred, test_pred, train_nom, val_nom, test_nom, train_idx, val_idx, test_idx, output_dir):
    """
    Plot all three data sets on one Williams plot
    """
    try:
        scores_dict = {
            'train': train,
            'val': val,
            'test': test
        }
        train_inv = np.linalg.pinv(train.T @ train)
        leverage_dict = {}
        for dset, scores in scores_dict.items():
            leverage_dict[dset] = np.diag(scores @ train_inv @ scores.T)
              
        train_lev = leverage_dict['train']
        val_lev = leverage_dict['val']
        test_lev = leverage_dict['test']
        
    except Exception as e:
        logger.error(f'The error in leverage calculation is: {e}')
        return
    
    try:
        pred_dict = {
            'train': {'pred': train_pred, 'nom': train_nom},
            'val': {'pred': val_pred, 'nom': val_nom},
            'test': {'pred': test_pred, 'nom': test_nom}
        }

        std_residual_dict = {}  
        for name, data in pred_dict.items():
            residual = data['nom'] - data['pred']
            std_residual_dict[name] = (residual - np.mean(residual))/(np.std(residual) + 1e-9)
            
        train_std_residuals = std_residual_dict['train']
        val_std_residuals = std_residual_dict['val']
        test_std_residuals = std_residual_dict['test']
    except Exception as e:
        logger.error(f"The error in std_residual calculation is: {e}")
        return
        
    # Critical leverage threshold
    p = train.shape[1]  # Number of variables
    n = len(train_pred)
    h_crit = 3 * (p + 1) / n
    
    plt.figure(figsize=(10,8))
    plt.scatter(train_lev, train_std_residuals, label='Train', edgecolors='k', color='blue', s=60)
    plt.scatter(val_lev, val_std_residuals, label='Validation', edgecolors='k', color='green', s=60)
    plt.scatter(test_lev, test_std_residuals, label='Test', marker='D', edgecolors='k', color='orange', s=60)
    
    plt.axhline(y=3, color='r', linestyle='--')
    plt.axhline(y=-3, color='r', linestyle='--')
    plt.axvline(x=h_crit, color='g', linestyle='--')
    plt.annotate(f'h* = {h_crit:0.2f}', (h_crit, np.min(train_std_residuals)), fontsize=16)
    plt.legend(fontsize=14, loc='upper right')
    plt.xlabel('Leverage', fontsize=14)
    plt.ylabel('std residuals', fontsize=14)
    plt.title('Williams plot', fontsize=16)
    plt.savefig(os.path.join(output_dir, 'Williams_Plot.png'), dpi=300)
    plt.show()

def evaluate_statistics_for_datasets(model, train_loader, val_loader, test_loader, device):
    """
    Computes typical regression statistics (MSE, R², slope, intercept) 
    for three datasets: train, val, test.
    Returns a dictionary of results.
    """
    results = {}
    for name, loader in zip(['train', 'val', 'test'], [train_loader, val_loader, test_loader]):
        avg_loss, r2, slope, intercept, preds, trues = evaluate(model, loader, device)
        mae = mean_absolute_error(trues, preds)
        results[name] = {
            'MSE': avg_loss,
            'MAE': mae,
            'R2': r2,
            'Slope': slope,
            'Intercept': intercept
        }
    return results

def plot_true_vs_predicted_plt(true_values, predicted_values, output_dir, idx, dataset_label='Training', color='blue'):
    """Plot true vs predicted using plotly"""
    x = np.array(true_values, dtype=float)
    y = np.array(predicted_values, dtype=float)
    
    # Add a constant term for intercept
    X = sm.add_constant(x)
    
    # Fit the regression model: y = intercept + slope*x
    model = sm.OLS(y, X).fit()
    
    # Extract slope, intercept, standard errors, R²
    intercept = model.params[0]
    slope = model.params[1]
    intercept_se = model.bse[0]
    slope_se = model.bse[1]
    r_squared = model.rsquared
    
    # Generate points for the best-fit line
    x_line = np.linspace(x.min(), x.max(), 100)
    X_line = sm.add_constant(x_line)
    y_line = model.predict(X_line)
    
    residuals = y - x
    std_res = np.std(residuals)
    n = len(x)
    standard_error = std_res * np.sqrt(1 + 1/n + (x - np.mean(x))**2 / np.sum((x - np.mean(x))**2))
    t_val = stats.t.ppf(0.975, n - 2)  # 95% confidence
    y_fit = model.predict(X)
    upper_bound = y_fit + t_val * standard_error
    lower_bound = y_fit - t_val * standard_error
    
    # Create the plot
    fig = go.Figure()
    
    # Scatter plot of true vs. predicted
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='markers', 
        marker=dict(color=color, opacity=0.6), 
        text=idx,
        name=f'{dataset_label} Data'
    ))
    
    # Plot the best-fit line
    fig.add_trace(go.Scatter(
        x=x_line, y=y_line, mode='lines', 
        line=dict(color=color, width=2), 
        name='Best-fit line'
    ))
    
    # Plot the confidence interval
    fig.add_trace(go.Scatter(
        x=np.concatenate([x, x[::-1]]),
        y=np.concatenate([upper_bound, lower_bound[::-1]]),
        fill='toself',
        fillcolor='rgba(128, 128, 128, 0.3)',
        line=dict(color='rgba(255, 255, 255, 0)'),
        hoverinfo="skip",
        showlegend=False,
        name='95% Confidence Interval'
    ))

    # Define the text for the annotation
    eq_text = (
        f"y = {intercept:.3f} (±{intercept_se:.3f}) + "
        f"{slope:.3f} (±{slope_se:.3f}) × x<br>"
        f"R² = {r_squared:.3f}"
    )
    
    # Add annotation to the plot
    fig.add_annotation(
        xref="paper", yref="paper",
        x=0.05, y=0.95, showarrow=False,
        text=eq_text,
        bgcolor='white'
    )
    
    # Format the plot
    fig.update_layout(
        title=f'True vs. Predicted pAffinity ({dataset_label})',
        xaxis_title='True pAffinity',
        yaxis_title='Predicted pAffinity',
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=0, r=0, t=30, b=30),
        template="plotly_white"
    )
    
    # Save the plot as an HTML file
    pio.write_html(fig, file=os.path.join(output_dir, f"True_vs_Predicted_{dataset_label}_set.html"))
    
    return fig

def plot_true_vs_predicted(true_values, predicted_values, output_dir, idx, dataset_label='Training', color='blue'):
    """Plot true vs predicted using matplotlib"""
    x = np.array(true_values, dtype=float)
    y = np.array(predicted_values, dtype=float)
    
    # Add a constant term for intercept
    X = sm.add_constant(x)
    
    # Fit the regression model: y = intercept + slope*x
    model = sm.OLS(y, X).fit()
    
    # Extract slope, intercept, standard errors, R²
    intercept = model.params[0]
    slope = model.params[1]
    intercept_se = model.bse[0]
    slope_se = model.bse[1]
    r_squared = model.rsquared
    
    # Generate points for the regression line
    x_line = np.linspace(x.min(), x.max(), 100)
    X_line = sm.add_constant(x_line)
    predictions = model.get_prediction(X_line)
    pred_summary = predictions.summary_frame(alpha=0.05)
    lower_bound_regression = pred_summary["mean_ci_lower"]
    upper_bound_regression = pred_summary["mean_ci_upper"]
    
    pred_summary_99 = predictions.summary_frame(alpha=0.01)
    lower_bound_regression_99 = pred_summary_99["mean_ci_lower"]
    upper_bound_regression_99 = pred_summary_99["mean_ci_upper"]
    
    # Calculate confidence interval
    residuals = y - x
    std_res = np.std(residuals)
    n = len(x)
    standard_error = std_res * np.sqrt(1 + 1/n + (x - np.mean(x))**2 / np.sum((x - np.mean(x))**2))
    t_val = stats.t.ppf(0.975, n - 2)
    y_fit = model.predict(X)
    upper_bound_prediction = y_fit + t_val * standard_error
    lower_bound_prediction = y_fit - t_val * standard_error
    
    t_val_99 = stats.t.ppf(0.999, n - 2)
    upper_bound_prediction_99 = y_fit + t_val_99 * standard_error
    lower_bound_prediction_99 = y_fit - t_val_99 * standard_error

    # Create the plot
    fig, ax = plt.subplots(figsize=(7, 7))
    
    # Fill the confidence interval around the regression line
    ax.fill_between(
        x_line, lower_bound_regression_99, upper_bound_regression_99,
        color='darkgray', alpha=0.9, label='99% CI (Regression Line)'
    )
    
    ax.fill_between(
        x_line, lower_bound_regression, upper_bound_regression,
        color='yellow', alpha=0.8, label='95% CI (Regression Line)'
    )

    # Fill the confidence interval
    ax.fill_between(x, lower_bound_prediction, upper_bound_prediction, 
                    color='red', alpha=0.2, 
                    label='95% Confidence Interval')
    
    ax.fill_between(x, lower_bound_prediction_99, upper_bound_prediction_99, 
                    color='purple', alpha=0.2, 
                    label='99% Confidence Interval')
    
    # Scatter plot of true vs. predicted
    ax.scatter(x, y, color=color, alpha=0.5, label=f'{dataset_label} Data')
    
    # Plot the regression line
    ax.plot(x_line, predictions.predicted_mean, color=color, linewidth=2, label='Best-fit line')
        
    # Define the text for the annotation
    eq_text = (
        f"y = {intercept:.3f} (±{intercept_se:.3f}) + "
        f"{slope:.3f} (±{slope_se:.3f}) × x"
        f"\nR² = {r_squared:.3f}"
    )
    
    # Place annotation inside the plot
    ax.annotate(eq_text, xy=(0.05, 0.95), xycoords='axes fraction',
                fontsize=10, backgroundcolor='white',
                verticalalignment='top')
    
    # Format the plot
    plt.xlim(min(x_line)-1, max(x_line)+1)
    plt.ylim(min(x_line)-1, max(x_line)+1)
    ax.set_xlabel('True pIC50', fontsize=12)
    ax.set_ylabel('Predicted pIC50', fontsize=12)
    ax.legend(loc='lower right')
    plt.savefig(os.path.join(output_dir, f"True_vs_Predicted_{dataset_label}_set.png"), dpi=300)
    
    # Adjust layout
    plt.tight_layout()
    
    return fig, ax

def plot_residual_histogram(residuals, output_path):
    """Plot histogram of residuals"""
    plt.figure(figsize=(7,5))

    # Histogram
    plt.hist(residuals, bins=40, range=(-1,1), density=True,
             alpha=0.5, color='skyblue', edgecolor='black')

    # KDE curve
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(residuals)
    x_vals = np.linspace(min(residuals), max(residuals), 200)
    plt.plot(x_vals, kde(x_vals), color='blue', linewidth=2)

    # Mean line
    mean_val = np.mean(residuals)
    plt.axvline(mean_val, color='black', linestyle='--', linewidth=1.5)

    # Labels
    plt.title("Histogram of Residuals")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()

# Helper function to extract graph features
def extract_graph_features(model, loader, device):
    """Extract graph features for leverage calculation"""
    model.eval()
    outputs = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            # Pass data through GNN up to before final layer
            x = data.x
            for i, (conv, bn) in enumerate(zip(model.convs, model.bns)):
                x = conv(x, data.edge_index, data.edge_attr)
                x = bn(x)
                x = F.relu(x)
            # Global pooling
            x = global_max_pool(x, data.batch)
            # Concat global features
            x = torch.cat([x, data.u], dim=-1)
            outputs.append(x.cpu().numpy())
    return np.vstack(outputs)