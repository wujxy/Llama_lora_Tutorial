#!/bin/bash

# LoRA Model Testing Script
# This script tests a LoRA-finetuned Llama model using a YAML configuration file.
#
# Usage:
#   ./scripts/lora_test.sh [config_file]
#   ./scripts/lora_test.sh                               # Use default config
#   ./scripts/lora_test.sh config/custom_config.yaml     # Use custom config
#
# Example:
#   bash scripts/lora_test.sh config/lora_test_config.yaml

set -e  # Exit on error

# Default configuration file
DEFAULT_CONFIG="config/lora_test_config.yaml"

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
echo "LoRA Model Testing Script"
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

# Run the test script
echo "Starting LoRA model testing..."
echo

cd "$PROJECT_ROOT"
python src/lora_test.py --config "$CONFIG_FILE"

echo
echo "=================================="
echo "LoRA Model Testing Complete!"
echo "=================================="
