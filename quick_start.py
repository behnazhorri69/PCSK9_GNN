#!/usr/bin/env python
"""Quick start script for the GNN Molecular Property Prediction package."""

import os
import sys
import argparse

def main():
    parser = argparse.ArgumentParser(
        description="Quick start for GNN Molecular Property Prediction"
    )
    parser.add_argument(
        "--install", action="store_true", help="Install the package in development mode"
    )
    parser.add_argument(
        "--test", action="store_true", help="Run tests to verify installation"
    )
    parser.add_argument(
        "--example", action="store_true", help="Run an example training session"
    )
    
    args = parser.parse_args()
    
    if args.install:
        print("Installing package in development mode...")
        os.system("pip install -e .")
        print("Installation complete!")
    
    if args.test:
        print("Running tests...")
        os.system("python -m pytest tests/ -v")
    
    if args.example:
        print("Running example...")
        # Import and run example
        try:
            from examples.example_usage import run_example
            run_example()
        except ImportError:
            print("Example module not found. Make sure the package is installed.")
    
    if not any([args.install, args.test, args.example]):
        print("GNN Molecular Property Prediction Package")
        print("=" * 50)
        print("Usage options:")
        print("  --install    : Install the package in development mode")
        print("  --test       : Run tests to verify installation")
        print("  --example    : Run an example training session")
        print("\nFor more information, see README.md")

if __name__ == "__main__":
    main()