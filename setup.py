from setuptools import setup, find_packages
import os

# Read the README file for long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements from requirements.txt
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = fh.read().splitlines()

# Get version from a version file or set default
def get_version():
    version_file = os.path.join("src", "version.py")
    if os.path.exists(version_file):
        with open(version_file, "r") as f:
            for line in f:
                if line.startswith("__version__"):
                    return line.split("=")[1].strip().strip('"').strip("'")
    return "1.0.0"

setup(
    name="gnn-molecular-prediction",
    version=get_version(),
    author="Your Name",
    author_email="your.email@example.com",
    description="Graph Neural Network for Molecular Property Prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/gnn-molecular-prediction",
    project_urls={
        "Bug Tracker": "https://github.com/yourusername/gnn-molecular-prediction/issues",
        "Documentation": "https://github.com/yourusername/gnn-molecular-prediction#readme",
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Chemistry",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "flake8>=6.0",
            "isort>=5.12",
            "pre-commit>=3.0",
            "jupyter>=1.0",
            "notebook>=6.5",
        ],
        "docs": [
            "sphinx>=7.0",
            "sphinx-rtd-theme>=1.3",
            "sphinx-autodoc-typehints>=1.24",
            "nbsphinx>=0.9",
        ],
        "gpu": [
            "torch>=2.0.0",
            "torch-geometric>=2.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "gnn-train=gnn_model.train:main",
            "gnn-evaluate=gnn_model.evaluate:main",
            "gnn-predict=gnn_model.predict:main",
        ],
    },
    include_package_data=True,
    package_data={
        "gnn_model": [
            "data/*.txt",
            "data/*.csv",
            "data/*.xlsx",
            "models/*.pt",
        ],
    },
    keywords=[
        "gnn",
        "graph-neural-network",
        "molecular-property-prediction",
        "cheminformatics",
        "machine-learning",
        "deep-learning",
        "rdkit",
        "pytorch",
        "pytorch-geometric",
    ],
    license="MIT",
    platforms=["any"],
)