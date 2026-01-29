"""
GNN Molecular Property Prediction Package

A comprehensive package for predicting molecular properties using Graph Neural Networks.
"""

from .gnn_model import (
    SMILESDataset,
    EdgeNet,
    featurize_atom,
    featurize_bond,
    get_global_features,
    train_one_epoch,
    evaluate,
    plot_true_vs_predicted,
    plot_residual_histogram,
    extract_graph_features,
    williams_plot,
)

from .version import __version__, __version_info__, __author__, __email__, __license__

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
    '__version__',
    '__version_info__',
    '__author__',
    '__email__',
    '__license__',
]