#!/bin/bash

# LoRA Fine-tuning Script
# This script runs LoRA fine-tuning on Llama models using a YAML configuration file.
#
# Usage:
#   ./scripts/lora_tuning.sh [config_file]
#   ./scripts/lora_tuning.sh                              # Use default config
#   ./scripts/lora_tuning.sh config/custom_config.yaml    # Use custom config
#
# For testing (1 batch), modify max_steps in the config file:
#   max_steps: 1
#
# Example:
#   bash scripts/lora_tuning.sh config/lora_tuning_config.yaml

set -e  # Exit on error

# Default configuration file
DEFAULT_CONFIG="config/lora_tuning_config.yaml"

# Parse arguments
CONFIG_FILE="${1:-$DEFAULT_CONFIG}"

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file '$CONFIG_FILE' not found!"
    echo "Usage: $0 [config_file]"
    exit 1
fi

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=================================="
echo "LoRA Fine-tuning Script"
echo "=================================="
echo "Configuration file: $CONFIG_FILE"
echo "Project root: $PROJECT_ROOT"
echo "=================================="
echo

# Check if Python is available
if ! command -v python &> /dev/null; then
    echo "Error: Python not found. Please install Python 3.8+."
    exit 1
fi

# Install dependencies if needed (optional)
# pip install transformers accelerate bitsandbytes peft datasets pyyaml torch

# Run the tuning script
echo "Starting LoRA fine-tuning..."
echo

cd "$PROJECT_ROOT"
python src/lora_tuning.py --config "$CONFIG_FILE"

echo
echo "=================================="
echo "LoRA Fine-tuning Complete!"
echo "=================================="
