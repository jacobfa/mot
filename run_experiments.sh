#!/bin/bash

# Mixture of Thoughts (MoT) DDP Training Script
# This script runs MoT experiments with the same setup as RouterDC
# Supports multi-GPU training with customizable GPU selection

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
CONFIG_FILE="configs/routerdc_mot_config.json"
GPUS="0,1,2,3,4,5,6,7"
NUM_GPUS="8"
EXPERIMENT_NAME=""
WANDB_MODE="online"
MASTER_PORT="12355"
LOG_DIR="logs"
RESUME_CHECKPOINT=""
CACHE_DIR="$HOME/.cache/huggingface/hub"
CHECK_CACHE="true"

# Function to display usage
usage() {
    echo -e "${GREEN}Usage: $0 [OPTIONS]${NC}"
    echo ""
    echo "Options:"
    echo "  -g, --gpus          GPU IDs to use (e.g., '0,1,2,3' or '0' for single GPU)"
    echo "  -n, --num-gpus      Number of GPUs to use (alternative to specifying IDs)"
    echo "  -c, --config        Path to configuration file (default: configs/routerdc_mot_config.json)"
    echo "  -e, --exp-name      Experiment name for logging"
    echo "  -w, --wandb-mode    WandB mode: online, offline, disabled (default: online)"
    echo "  -p, --port          Master port for DDP (default: 12355)"
    echo "  -r, --resume        Path to checkpoint to resume from"
    echo "  -l, --log-dir       Directory for logs (default: logs)"
    echo "  --cache-dir         HuggingFace cache directory (default: ~/.cache/huggingface/hub)"
    echo "  --skip-cache-check  Skip checking if models are cached"
    echo "  -h, --help          Display this help message"
    echo ""
    echo "Examples:"
    echo "  # Run on GPUs 0 and 1"
    echo "  $0 --gpus 0,1 --exp-name mot_experiment_1"
    echo ""
    echo "  # Run on 4 GPUs automatically selected"
    echo "  $0 --num-gpus 4 --exp-name mot_experiment_2"
    echo ""
    echo "  # Run with custom config and offline wandb"
    echo "  $0 --gpus 0,1,2,3 --config my_config.json --wandb-mode offline"
    exit 0
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -g|--gpus)
            GPUS="$2"
            shift 2
            ;;
        -n|--num-gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -e|--exp-name)
            EXPERIMENT_NAME="$2"
            shift 2
            ;;
        -w|--wandb-mode)
            WANDB_MODE="$2"
            shift 2
            ;;
        -p|--port)
            MASTER_PORT="$2"
            shift 2
            ;;
        -r|--resume)
            RESUME_CHECKPOINT="$2"
            shift 2
            ;;
        -l|--log-dir)
            LOG_DIR="$2"
            shift 2
            ;;
        --cache-dir)
            CACHE_DIR="$2"
            shift 2
            ;;
        --skip-cache-check)
            CHECK_CACHE="false"
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            usage
            ;;
    esac
done

# Validate inputs
if [[ -z "$GPUS" ]] && [[ -z "$NUM_GPUS" ]]; then
    echo -e "${YELLOW}No GPUs specified. Detecting available GPUs...${NC}"
    NUM_GPUS=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -n1)
    echo -e "${GREEN}Found $NUM_GPUS GPU(s). Using all available GPUs.${NC}"
fi

# Set CUDA_VISIBLE_DEVICES if specific GPUs are requested
if [[ -n "$GPUS" ]]; then
    export CUDA_VISIBLE_DEVICES=$GPUS
    # Count the number of GPUs
    IFS=',' read -ra GPU_ARRAY <<< "$GPUS"
    WORLD_SIZE=${#GPU_ARRAY[@]}
    echo -e "${GREEN}Using GPUs: $GPUS (Total: $WORLD_SIZE)${NC}"
elif [[ -n "$NUM_GPUS" ]]; then
    WORLD_SIZE=$NUM_GPUS
    echo -e "${GREEN}Using $WORLD_SIZE GPU(s)${NC}"
else
    WORLD_SIZE=1
fi

# Check if config file exists
if [[ ! -f "$CONFIG_FILE" ]]; then
    echo -e "${RED}Configuration file not found: $CONFIG_FILE${NC}"
    exit 1
fi

# Set experiment name if not provided
if [[ -z "$EXPERIMENT_NAME" ]]; then
    EXPERIMENT_NAME="mot_exp_$(date +%Y%m%d_%H%M%S)"
    echo -e "${YELLOW}No experiment name provided. Using: $EXPERIMENT_NAME${NC}"
fi

# Create log directory
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${EXPERIMENT_NAME}.log"

# Set environment variables
export WANDB_MODE=$WANDB_MODE
export MASTER_ADDR=${MASTER_ADDR:-localhost}
export MASTER_PORT=$MASTER_PORT
export OMP_NUM_THREADS=1

# Print experiment configuration
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Mixture of Thoughts DDP Training${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "${GREEN}Configuration:${NC}"
echo "  Config File: $CONFIG_FILE"
echo "  Experiment Name: $EXPERIMENT_NAME"
echo "  World Size: $WORLD_SIZE"
echo "  Master Port: $MASTER_PORT"
echo "  WandB Mode: $WANDB_MODE"
echo "  Log File: $LOG_FILE"
if [[ -n "$RESUME_CHECKPOINT" ]]; then
    echo "  Resume From: $RESUME_CHECKPOINT"
fi
echo -e "${BLUE}========================================${NC}"

# Function to check if models are cached
check_models_cached() {
    echo -e "${YELLOW}Checking model cache...${NC}"
    
    # Use Python to check cache
    python -c "
import json
import os
from pathlib import Path
from huggingface_hub import try_to_load_from_cache

# Load config
with open('$CONFIG_FILE', 'r') as f:
    config = json.load(f)

models = config.get('expert_models', [])
cache_dir = os.path.expanduser('$CACHE_DIR')

print(f'Cache directory: {cache_dir}')
print(f'Checking {len(models)} models...\n')

all_cached = True
cached_models = []
missing_models = []

for model in models:
    # Check if config.json exists in cache (indicates model is cached)
    try:
        cached_file = try_to_load_from_cache(
            model, 
            'config.json',
            cache_dir=cache_dir
        )
        if cached_file and Path(cached_file).exists():
            cached_models.append(model)
            print(f'  ✓ {model} (cached)')
        else:
            missing_models.append(model)
            print(f'  ✗ {model} (not cached)')
            all_cached = False
    except:
        missing_models.append(model)
        print(f'  ✗ {model} (not cached)')
        all_cached = False

print(f'\nSummary:')
print(f'  Cached: {len(cached_models)}/{len(models)}')

if not all_cached:
    print(f'\nMissing models:')
    for model in missing_models:
        print(f'  - {model}')
    print(f'\nPlease run: ./download_experts_tmux.sh start')
    exit(1)
else:
    print(f'\n✓ All models are cached and ready!')
    exit(0)
" 2>/dev/null
    
    return $?
}

# Function to update config with experiment name
update_config() {
    # Create a temporary config with updated experiment name
    TEMP_CONFIG="/tmp/mot_config_${EXPERIMENT_NAME}.json"
    
    python -c "
import json
import sys
import os

with open('$CONFIG_FILE', 'r') as f:
    config = json.load(f)

config['experiment_name'] = '$EXPERIMENT_NAME'
config['infrastructure']['output_dir'] = f\"experiments/{config['experiment_name']}\"

# Set cache directory
config['cache_dir'] = os.path.expanduser('$CACHE_DIR')

# Add resume checkpoint if specified
if '$RESUME_CHECKPOINT':
    config['resume_checkpoint'] = '$RESUME_CHECKPOINT'

with open('$TEMP_CONFIG', 'w') as f:
    json.dump(config, f, indent=2)
    
print(f'Updated config saved to: $TEMP_CONFIG')
"
    
    CONFIG_FILE=$TEMP_CONFIG
}

# Function to run training
run_training() {
    echo -e "${GREEN}Starting training...${NC}"
    
    if [[ $WORLD_SIZE -eq 1 ]]; then
        # Single GPU training
        echo -e "${YELLOW}Running single GPU training...${NC}"
        python train_ddp.py \
            --config "$CONFIG_FILE" \
            --world-size 1 \
            2>&1 | tee "$LOG_FILE"
    else
        # Multi-GPU training with DDP
        echo -e "${YELLOW}Running DDP training on $WORLD_SIZE GPUs...${NC}"
        
        # Use torchrun for better DDP support
        if command -v torchrun &> /dev/null; then
            echo "Using torchrun for DDP..."
            torchrun \
                --nproc_per_node=$WORLD_SIZE \
                --master_addr=$MASTER_ADDR \
                --master_port=$MASTER_PORT \
                train_ddp.py \
                --config "$CONFIG_FILE" \
                2>&1 | tee "$LOG_FILE"
        else
            # Fallback to python -m torch.distributed.launch
            echo "Using torch.distributed.launch for DDP..."
            python -m torch.distributed.launch \
                --nproc_per_node=$WORLD_SIZE \
                --master_addr=$MASTER_ADDR \
                --master_port=$MASTER_PORT \
                train_ddp.py \
                --config "$CONFIG_FILE" \
                2>&1 | tee "$LOG_FILE"
        fi
    fi
    
    # Check exit status
    if [[ $? -eq 0 ]]; then
        echo -e "${GREEN}Training completed successfully!${NC}"
    else
        echo -e "${RED}Training failed! Check the log file: $LOG_FILE${NC}"
        exit 1
    fi
}

# Function to run evaluation
run_evaluation() {
    echo -e "${GREEN}Running evaluation...${NC}"
    
    python evaluate.py \
        --config "$CONFIG_FILE" \
        --checkpoint "experiments/${EXPERIMENT_NAME}/best_model.pt" \
        --output-dir "experiments/${EXPERIMENT_NAME}/eval_results" \
        2>&1 | tee -a "$LOG_FILE"
}

# Main execution
main() {
    # Update config with experiment name (needed for cache check)
    update_config
    
    # Display cache information
    echo -e "${CYAN}Cache Configuration:${NC}"
    echo "  Cache Directory: $CACHE_DIR"
    echo ""
    
    # Check if models are cached (unless skipped)
    if [[ "$CHECK_CACHE" == "true" ]]; then
        echo -e "${YELLOW}Verifying models are cached...${NC}"
        if check_models_cached; then
            echo -e "${GREEN}✓ All models are cached and ready!${NC}"
        else
            echo -e "${RED}✗ Some models are not cached!${NC}"
            echo -e "${YELLOW}Run './download_experts_tmux.sh start' to download missing models${NC}"
            echo -e "${YELLOW}Or use '--skip-cache-check' to proceed anyway (models will download during training)${NC}"
            exit 1
        fi
    else
        echo -e "${YELLOW}Skipping cache check - models will be downloaded if needed${NC}"
    fi
    
    # Create experiment directory
    mkdir -p "experiments/${EXPERIMENT_NAME}"
    
    # Copy config to experiment directory for reference
    cp "$CONFIG_FILE" "experiments/${EXPERIMENT_NAME}/config.json"
    
    # Print GPU information
    echo -e "${YELLOW}GPU Information:${NC}"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    echo ""
    
    # Run training
    run_training
    
    # Optionally run evaluation after training
    read -p "Do you want to run evaluation? (y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        run_evaluation
    fi
    
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}Experiment completed: $EXPERIMENT_NAME${NC}"
    echo -e "${GREEN}Results saved in: experiments/${EXPERIMENT_NAME}${NC}"
    echo -e "${GREEN}Log file: $LOG_FILE${NC}"
    echo -e "${GREEN}========================================${NC}"
}

# Trap to handle interrupts gracefully
trap 'echo -e "\n${RED}Training interrupted!${NC}"; exit 1' INT TERM

# Run main function
main
