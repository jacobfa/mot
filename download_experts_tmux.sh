#!/bin/bash

# Mixture of Thoughts - Expert Model Downloader with tmux
# This script manages background downloading of expert models using tmux

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Configuration
TMUX_SESSION="mot_download"
CONFIG_FILE="${CONFIG_FILE:-configs/routerdc_mot_config.json}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/huggingface/hub}"
LOG_FILE="download_experts_$(date +%Y%m%d_%H%M%S).log"
LOG_DIR="logs/downloads"
PYTHON_ENV="${PYTHON_ENV:-python}"

# Create log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Function to display usage
usage() {
    echo -e "${GREEN}Usage: $0 [COMMAND] [OPTIONS]${NC}"
    echo ""
    echo "Commands:"
    echo "  start       Start downloading models in background"
    echo "  stop        Stop the download process"
    echo "  status      Check if download is running"
    echo "  attach      Attach to the tmux session to see progress"
    echo "  logs        Show recent logs"
    echo "  tail        Follow logs in real-time"
    echo "  list        List models to be downloaded"
    echo "  clean       Clean up finished tmux session"
    echo ""
    echo "Options for 'start' command:"
    echo "  --config FILE       Configuration file (default: configs/routerdc_mot_config.json)"
    echo "  --force             Force re-download even if cached"
    echo "  --workers N         Number of parallel downloads (default: 3)"
    echo "  --token TOKEN       HuggingFace token for gated models"
    echo "  --no-tokenizer      Skip downloading tokenizers"
    echo "  --models MODEL1...  Specific models to download"
    echo ""
    echo "Examples:"
    echo "  # Start downloading all models from config"
    echo "  $0 start"
    echo ""
    echo "  # Start with custom settings"
    echo "  $0 start --workers 5 --force"
    echo ""
    echo "  # Check download status"
    echo "  $0 status"
    echo ""
    echo "  # Attach to see live progress"
    echo "  $0 attach"
    echo ""
    echo "  # Stop downloads"
    echo "  $0 stop"
    exit 0
}

# Function to check if tmux session exists
session_exists() {
    tmux has-session -t "$TMUX_SESSION" 2>/dev/null
    return $?
}

# Function to start download
start_download() {
    # Check if session already exists
    if session_exists; then
        echo -e "${YELLOW}Download session already running!${NC}"
        echo -e "Use '$0 attach' to view progress or '$0 stop' to stop it."
        exit 1
    fi
    
    # Parse additional arguments
    EXTRA_ARGS=""
    FORCE_DOWNLOAD=""
    WORKERS="3"
    TOKEN=""
    NO_TOKENIZER=""
    SPECIFIC_MODELS=""
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            --config)
                CONFIG_FILE="$2"
                shift 2
                ;;
            --force)
                FORCE_DOWNLOAD="--force-download"
                shift
                ;;
            --workers)
                WORKERS="$2"
                shift 2
                ;;
            --token)
                TOKEN="--token $2"
                shift 2
                ;;
            --no-tokenizer)
                NO_TOKENIZER="--no-tokenizer"
                shift
                ;;
            --models)
                shift
                SPECIFIC_MODELS="--models"
                while [[ $# -gt 0 ]] && [[ ! "$1" =~ ^-- ]]; do
                    SPECIFIC_MODELS="$SPECIFIC_MODELS $1"
                    shift
                done
                ;;
            *)
                shift
                ;;
        esac
    done
    
    # Check if config file exists
    if [[ ! -f "$CONFIG_FILE" ]] && [[ -z "$SPECIFIC_MODELS" ]]; then
        echo -e "${RED}Configuration file not found: $CONFIG_FILE${NC}"
        exit 1
    fi
    
    # Prepare the download command
    DOWNLOAD_CMD="$PYTHON_ENV download_experts.py \
        --config $CONFIG_FILE \
        --max-workers $WORKERS \
        $FORCE_DOWNLOAD \
        $TOKEN \
        $NO_TOKENIZER \
        $SPECIFIC_MODELS"
    
    # Create a script that will be run in tmux
    TMUX_SCRIPT="/tmp/mot_download_script_$$.sh"
    cat > "$TMUX_SCRIPT" << EOF
#!/bin/bash
# Temporary script for tmux session

# Change to MoT directory
cd $(pwd)

# Set up environment
export PYTHONUNBUFFERED=1

# Add HF token from environment if available
if [ -n "\$HF_TOKEN" ]; then
    export HF_TOKEN=\$HF_TOKEN
fi

# Print start information
echo "=========================================="
echo "MoT Expert Model Download"
echo "Started at: \$(date)"
echo "Configuration: $CONFIG_FILE"
echo "Workers: $WORKERS"
echo "Log file: $LOG_DIR/$LOG_FILE"
echo "=========================================="
echo ""

# Run the download script and capture output
$DOWNLOAD_CMD 2>&1 | tee "$LOG_DIR/$LOG_FILE"

# Print completion message
echo ""
echo "=========================================="
echo "Download completed at: \$(date)"
echo "Check the log file for details: $LOG_DIR/$LOG_FILE"
echo "=========================================="

# Keep session alive for a moment to show completion
sleep 5
EOF
    
    chmod +x "$TMUX_SCRIPT"
    
    # Create tmux session and run the script
    echo -e "${GREEN}Starting download in background tmux session: $TMUX_SESSION${NC}"
    echo -e "${YELLOW}Configuration:${NC}"
    echo "  Config file: $CONFIG_FILE"
    echo "  Workers: $WORKERS"
    echo "  Force download: $([ -n "$FORCE_DOWNLOAD" ] && echo "Yes" || echo "No")"
    echo "  Log file: $LOG_DIR/$LOG_FILE"
    
    # Start tmux session
    tmux new-session -d -s "$TMUX_SESSION" "bash $TMUX_SCRIPT; rm -f $TMUX_SCRIPT"
    
    if [ $? -eq 0 ]; then
        echo ""
        echo -e "${GREEN}✓ Download started successfully!${NC}"
        echo ""
        echo -e "${CYAN}Useful commands:${NC}"
        echo "  View progress:    $0 attach"
        echo "  Check status:     $0 status"
        echo "  View logs:        $0 logs"
        echo "  Follow logs:      $0 tail"
        echo "  Stop download:    $0 stop"
        echo ""
        echo -e "${YELLOW}The download will continue running even if you close this terminal.${NC}"
    else
        echo -e "${RED}Failed to start tmux session${NC}"
        rm -f "$TMUX_SCRIPT"
        exit 1
    fi
}

# Function to stop download
stop_download() {
    if ! session_exists; then
        echo -e "${YELLOW}No download session is running${NC}"
        exit 0
    fi
    
    echo -e "${YELLOW}Stopping download session...${NC}"
    tmux kill-session -t "$TMUX_SESSION"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Download session stopped${NC}"
    else
        echo -e "${RED}Failed to stop download session${NC}"
        exit 1
    fi
}

# Function to check status
check_status() {
    if session_exists; then
        echo -e "${GREEN}✓ Download is running${NC}"
        echo ""
        
        # Show some session info
        echo -e "${CYAN}Session Information:${NC}"
        tmux list-sessions | grep "$TMUX_SESSION"
        
        # Show recent log lines if available
        LATEST_LOG=$(ls -t "$LOG_DIR"/download_experts_*.log 2>/dev/null | head -n1)
        if [ -n "$LATEST_LOG" ]; then
            echo ""
            echo -e "${CYAN}Recent activity (last 5 lines):${NC}"
            tail -n 5 "$LATEST_LOG"
        fi
        
        echo ""
        echo -e "${YELLOW}Use '$0 attach' to see live progress${NC}"
    else
        echo -e "${YELLOW}⚠ No download session is running${NC}"
        
        # Check if there are completed logs
        if ls "$LOG_DIR"/download_experts_*.log 1> /dev/null 2>&1; then
            echo ""
            echo -e "${CYAN}Recent download logs found:${NC}"
            ls -lt "$LOG_DIR"/download_experts_*.log | head -n 3
        fi
    fi
}

# Function to attach to session
attach_to_session() {
    if ! session_exists; then
        echo -e "${YELLOW}No download session is running${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}Attaching to download session...${NC}"
    echo -e "${YELLOW}Press Ctrl+B then D to detach and return to this shell${NC}"
    sleep 2
    
    tmux attach-session -t "$TMUX_SESSION"
}

# Function to show logs
show_logs() {
    LATEST_LOG=$(ls -t "$LOG_DIR"/download_experts_*.log 2>/dev/null | head -n1)
    
    if [ -z "$LATEST_LOG" ]; then
        echo -e "${YELLOW}No log files found${NC}"
        exit 1
    fi
    
    echo -e "${CYAN}Showing log: $LATEST_LOG${NC}"
    echo "=========================================="
    cat "$LATEST_LOG"
}

# Function to tail logs
tail_logs() {
    LATEST_LOG=$(ls -t "$LOG_DIR"/download_experts_*.log 2>/dev/null | head -n1)
    
    if [ -z "$LATEST_LOG" ]; then
        echo -e "${YELLOW}No log files found${NC}"
        exit 1
    fi
    
    echo -e "${CYAN}Following log: $LATEST_LOG${NC}"
    echo -e "${YELLOW}Press Ctrl+C to stop${NC}"
    echo "=========================================="
    tail -f "$LATEST_LOG"
}

# Function to list models
list_models() {
    if [ ! -f "$CONFIG_FILE" ]; then
        echo -e "${RED}Configuration file not found: $CONFIG_FILE${NC}"
        exit 1
    fi
    
    echo -e "${CYAN}Models configured for download:${NC}"
    echo "=========================================="
    
    python -c "
import json
with open('$CONFIG_FILE', 'r') as f:
    config = json.load(f)
    models = config.get('expert_models', [])
    for i, model in enumerate(models, 1):
        print(f'{i}. {model}')
    print(f'\nTotal: {len(models)} models')
"
}

# Function to clean up finished session
clean_session() {
    if session_exists; then
        # Check if session has any active panes
        PANE_COUNT=$(tmux list-panes -t "$TMUX_SESSION" 2>/dev/null | wc -l)
        
        if [ "$PANE_COUNT" -eq 0 ]; then
            echo -e "${YELLOW}Cleaning up finished session...${NC}"
            tmux kill-session -t "$TMUX_SESSION" 2>/dev/null
            echo -e "${GREEN}✓ Session cleaned up${NC}"
        else
            echo -e "${YELLOW}Session is still active. Use '$0 stop' to force stop.${NC}"
        fi
    else
        echo -e "${GREEN}No session to clean up${NC}"
    fi
}

# Main script logic
if [ $# -eq 0 ]; then
    usage
fi

# Check if tmux is installed
if ! command -v tmux &> /dev/null; then
    echo -e "${RED}Error: tmux is not installed${NC}"
    echo "Please install tmux: sudo apt-get install tmux (Ubuntu/Debian) or equivalent"
    exit 1
fi

# Process commands
case "$1" in
    start)
        shift
        start_download "$@"
        ;;
    stop)
        stop_download
        ;;
    status)
        check_status
        ;;
    attach)
        attach_to_session
        ;;
    logs)
        show_logs
        ;;
    tail)
        tail_logs
        ;;
    list)
        list_models
        ;;
    clean)
        clean_session
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        echo "Use '$0 --help' for usage information"
        exit 1
        ;;
esac
