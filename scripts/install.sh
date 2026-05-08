#!/bin/bash
# ============================================================================
# MemBrain Installer
# ============================================================================
# Installation script for MemBrain — Associative Memory Engine for AI Agents.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/honey1000001001/membrain/main/scripts/install.sh | bash
#
# Or with options:
#   curl -fsSL ... | bash -s -- --skip-docker --branch develop
#
# ============================================================================

set -e

# ============================================================================
# Colors
# ============================================================================
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m'
BOLD='\033[1m'

# ============================================================================
# Configuration
# ============================================================================
REPO_URL_HTTPS="https://github.com/honey1000001001/membrain.git"
MEMBRAIN_HOME="${MEMBRAIN_HOME:-$HOME/.membrain}"
INSTALL_DIR="${MEMBRAIN_INSTALL_DIR:-$MEMBRAIN_HOME/membrain}"
PYTHON_VERSION="3.11"

# Options
USE_VENV=true
USE_DOCKER=true
RUN_SETUP=true
BRANCH="main"
SKIP_DOCKER=false

# ============================================================================
# Detect non-interactive mode
# ============================================================================
if [ -t 0 ]; then
    IS_INTERACTIVE=true
else
    IS_INTERACTIVE=false
fi

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --no-venv)
            USE_VENV=false
            shift
            ;;
        --skip-docker)
            SKIP_DOCKER=true
            shift
            ;;
        --skip-setup)
            RUN_SETUP=false
            shift
            ;;
        --branch)
            BRANCH="$2"
            shift 2
            ;;
        --dir)
            INSTALL_DIR="$2"
            shift 2
            ;;
        --membrain-home)
            MEMBRAIN_HOME="$2"
            INSTALL_DIR="$2/membrain"
            shift 2
            ;;
        -h|--help)
            echo "MemBrain Installer"
            echo ""
            echo "Usage: install.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --no-venv        Don't create virtual environment"
            echo "  --skip-docker    Skip Docker Compose setup"
            echo "  --skip-setup     Skip interactive configuration"
            echo "  --branch NAME    Git branch to install (default: main)"
            echo "  --dir PATH       Installation directory (default: ~/.membrain/membrain)"
            echo "  --membrain-home  Data directory (default: ~/.membrain)"
            echo "  -h, --help       Show this help"
            echo ""
            echo "Quick start:"
            echo "  curl -fsSL https://raw.githubusercontent.com/honey1000001001/membrain/main/scripts/install.sh | bash"
            echo ""
            echo "Docker Compose (recommended):"
            echo "  cd ~/.membrain/membrain && docker compose up -d"
            echo ""
            echo "Local development:"
            echo "  cd ~/.membrain/membrain && source .venv/bin/activate"
            echo "  uvicorn membrain.main:app --reload"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ============================================================================
# Helper functions
# ============================================================================
print_banner() {
    echo ""
    echo -e "${MAGENTA}${BOLD}"
    echo "┌─────────────────────────────────────────────────────────┐"
    echo "│            🧠 MemBrain Installer v1.0.0                  │"
    echo "├─────────────────────────────────────────────────────────┤"
    echo "│  Associative Memory Engine for AI Agents                 │"
    echo "│  https://github.com/honey1000001001/membrain             │"
    echo "└─────────────────────────────────────────────────────────┘"
    echo -e "${NC}"
}

log_info()    { echo -e "${CYAN}→${NC} $1"; }
log_success() { echo -e "${GREEN}✓${NC} $1"; }
log_warn()    { echo -e "${YELLOW}⚠${NC} $1"; }
log_error()   { echo -e "${RED}✗${NC} $1"; }

prompt_value() {
    local prompt_text="$1"
    local default_value="$2"
    local var_name="$3"
    local user_input=""

    if [ "$IS_INTERACTIVE" = true ]; then
        read -r -p "$prompt_text [$default_value]: " user_input || user_input=""
    elif [ -r /dev/tty ] && [ -w /dev/tty ]; then
        printf "%s [%s]: " "$prompt_text" "$default_value" > /dev/tty
        IFS= read -r user_input < /dev/tty || user_input=""
    fi

    if [ -z "$user_input" ]; then
        eval "$var_name=\"$default_value\""
    else
        eval "$var_name=\"$user_input\""
    fi
}

prompt_yes_no() {
    local question="$1"
    local default="${2:-yes}"
    local prompt_suffix
    local answer=""

    case "$default" in
        [yY]|[yY][eE][sS]|1) prompt_suffix="[Y/n]" ;;
        *) prompt_suffix="[y/N]" ;;
    esac

    if [ "$IS_INTERACTIVE" = true ]; then
        read -r -p "$question $prompt_suffix " answer || answer=""
    elif [ -r /dev/tty ] && [ -w /dev/tty ]; then
        printf "%s %s " "$question" "$prompt_suffix" > /dev/tty
        IFS= read -r answer < /dev/tty || answer=""
    fi

    answer="${answer#"${answer%%[![:space:]]*}"}"
    answer="${answer%"${answer##*[![:space:]]}"}"

    if [ -z "$answer" ]; then
        case "$default" in
            [yY]|[yY][eE][sS]|1) return 0 ;;
            *) return 1 ;;
        esac
    fi

    case "$answer" in
        [yY]|[yY][eE][sS]) return 0 ;;
        *) return 1 ;;
    esac
}

# ============================================================================
# System detection
# ============================================================================
detect_os() {
    case "$(uname -s)" in
        Linux*)  OS="linux" ;;
        Darwin*) OS="macos" ;;
        *)
            OS="unknown"
            log_warn "Unknown OS: $(uname -s)"
            ;;
    esac
    log_success "Detected: $OS"
}

# ============================================================================
# Dependency checks
# ============================================================================

install_uv() {
    log_info "Checking for uv package manager..."

    if command -v uv &> /dev/null; then
        UV_CMD="uv"
        log_success "uv found ($($UV_CMD --version 2>/dev/null))"
        return 0
    fi

    if [ -x "$HOME/.local/bin/uv" ]; then
        UV_CMD="$HOME/.local/bin/uv"
        log_success "uv found at ~/.local/bin"
        return 0
    fi

    log_info "Installing uv..."
    if curl -LsSf https://astral.sh/uv/install.sh | sh 2>/dev/null; then
        if [ -x "$HOME/.local/bin/uv" ]; then
            UV_CMD="$HOME/.local/bin/uv"
        elif command -v uv &> /dev/null; then
            UV_CMD="uv"
        else
            log_error "uv installed but not found on PATH"
            log_info "Add ~/.local/bin to your PATH and re-run"
            exit 1
        fi
        log_success "uv installed ($($UV_CMD --version 2>/dev/null))"
    else
        log_error "Failed to install uv"
        log_info "Install manually: https://docs.astral.sh/uv/getting-started/installation/"
        exit 1
    fi
}

check_python() {
    log_info "Checking Python $PYTHON_VERSION..."

    if PYTHON_PATH="$($UV_CMD python find "$PYTHON_VERSION" 2>/dev/null)"; then
        log_success "Python found: $($PYTHON_PATH --version 2>/dev/null)"
        return 0
    fi

    log_info "Python $PYTHON_VERSION not found, installing via uv..."
    $UV_CMD python install "$PYTHON_VERSION"
    PYTHON_PATH=$($UV_CMD python find "$PYTHON_VERSION")
    log_success "Python installed: $($PYTHON_PATH --version 2>/dev/null)"
}

check_git() {
    log_info "Checking Git..."

    if command -v git &> /dev/null; then
        log_success "Git $(git --version | awk '{print $3}') found"
        return 0
    fi

    log_error "Git not found"
    log_info "Install Git:"
    case "$OS" in
        linux)  log_info "  sudo apt install git  (Debian/Ubuntu)" ;;
        macos)  log_info "  xcode-select --install  or  brew install git" ;;
    esac
    exit 1
}

check_docker() {
    if [ "$SKIP_DOCKER" = true ]; then
        return 0
    fi

    log_info "Checking Docker..."

    if command -v docker &> /dev/null; then
        DOCKER_VERSION=$(docker --version 2>/dev/null | awk '{print $3}' | tr -d ',')
        log_success "Docker $DOCKER_VERSION found"
    else
        log_warn "Docker not found (optional — needed for Docker Compose deployment)"
        log_info "Install Docker: https://docs.docker.com/get-docker/"
        SKIP_DOCKER=true
        return 0
    fi

    if command -v docker &> /dev/null && docker compose version &> /dev/null; then
        log_success "Docker Compose found"
    else
        log_warn "Docker Compose not found (optional)"
        SKIP_DOCKER=true
    fi
}

# ============================================================================
# Clone / update repository
# ============================================================================
clone_or_update_repo() {
    log_info "Setting up MemBrain at $INSTALL_DIR..."

    if [ -d "$INSTALL_DIR/.git" ]; then
        log_info "Existing installation found, updating..."
        cd "$INSTALL_DIR"
        git fetch origin 2>/dev/null || true
        git checkout "$BRANCH" 2>/dev/null || true
        git pull origin "$BRANCH" 2>/dev/null || true
        log_success "Updated to latest $BRANCH"
    else
        mkdir -p "$(dirname "$INSTALL_DIR")"
        log_info "Cloning repository (branch: $BRANCH)..."
        git clone --branch "$BRANCH" "$REPO_URL_HTTPS" "$INSTALL_DIR"
        cd "$INSTALL_DIR"
        log_success "Repository cloned"
    fi
}

# ============================================================================
# Python virtual environment
# ============================================================================
setup_venv() {
    if [ "$USE_VENV" = false ]; then
        return 0
    fi

    cd "$INSTALL_DIR"
    log_info "Setting up Python virtual environment..."

    if [ -d ".venv" ]; then
        log_info "Removing old .venv..."
        rm -rf .venv
    fi

    $UV_CMD venv .venv --python "$PYTHON_VERSION"
    log_success "Virtual environment created"

    log_info "Installing dependencies..."
    $UV_CMD pip install -e ".[cli,dev]" 2>/dev/null || $UV_CMD pip install -e ".[cli]" 2>/dev/null || $UV_CMD pip install -e "."
    log_success "Dependencies installed"

    VENV_PYTHON="$INSTALL_DIR/.venv/bin/python"
    MEMBRAIN_CMD="$INSTALL_DIR/.venv/bin/membrain"
}

# ============================================================================
# Environment configuration
# ============================================================================
setup_env() {
    cd "$INSTALL_DIR"

    if [ ! -f ".env" ]; then
        if [ -f ".env.example" ]; then
            cp .env.example .env
            log_success "Created .env from template"
        fi
    else
        log_success ".env already exists"
    fi

    if [ "$RUN_SETUP" = false ]; then
        return 0
    fi

    if [ "$IS_INTERACTIVE" = false ]; then
        log_info "Non-interactive mode — skipping configuration wizard"
        log_info "Edit $INSTALL_DIR/.env to configure your settings"
        return 0
    fi

    echo ""
    echo -e "${CYAN}${BOLD}── Configuration Wizard ──${NC}"
    echo ""

    # LLM API Key
    prompt_value "MiMo API Key (get from platform.xiaomimimo.com)" "your-mimo-api-key-here" LLM_KEY
    if [ "$LLM_KEY" != "your-mimo-api-key-here" ]; then
        sed -i "s|^LLM_API_KEY=.*|LLM_API_KEY=$LLM_KEY|" .env
        log_success "LLM API Key configured"
    else
        log_warn "LLM API Key not set — edit .env before running"
    fi

    # LLM Base URL
    prompt_value "LLM Base URL" "https://token-plan-cn.xiaomimimo.com/v1" LLM_URL
    sed -i "s|^LLM_BASE_URL=.*|LLM_BASE_URL=$LLM_URL|" .env

    # LLM Model
    prompt_value "LLM Model" "mimo-v2.5" LLM_MODEL
    sed -i "s|^LLM_MODEL=.*|LLM_MODEL=$LLM_MODEL|" .env

    # Master Key for encryption
    MASTER_KEY_VAL=$(head -c 32 /dev/urandom | base64 | tr -dc 'a-zA-Z0-9' | head -c 32)
    sed -i "s|^MEMBRAIN_MASTER_KEY=.*|MEMBRAIN_MASTER_KEY=$MASTER_KEY_VAL|" .env
    log_success "Generated random master encryption key"

    # Database passwords (if using Docker Compose)
    if [ "$SKIP_DOCKER" = false ]; then
        PG_PASS=$(head -c 16 /dev/urandom | base64 | tr -dc 'a-zA-Z0-9' | head -c 16)
        REDIS_PASS=$(head -c 16 /dev/urandom | base64 | tr -dc 'a-zA-Z0-9' | head -c 16)
        NEO4J_PASS=$(head -c 16 /dev/urandom | base64 | tr -dc 'a-zA-Z0-9' | head -c 16)

        sed -i "s|^POSTGRES_PASSWORD=.*|POSTGRES_PASSWORD=$PG_PASS|" .env
        sed -i "s|^REDIS_PASSWORD=.*|REDIS_PASSWORD=$REDIS_PASS|" .env
        sed -i "s|^NEO4J_PASSWORD=.*|NEO4J_PASSWORD=$NEO4J_PASS|" .env
        log_success "Generated random database passwords"
    fi

    echo ""
    log_success "Configuration saved to $INSTALL_DIR/.env"
}

# ============================================================================
# PATH setup (symlink membrain command)
# ============================================================================
setup_path() {
    if [ "$USE_VENV" = false ]; then
        return 0
    fi

    log_info "Setting up membrain command..."

    COMMAND_LINK_DIR="$HOME/.local/bin"
    mkdir -p "$COMMAND_LINK_DIR"

    if [ -x "$MEMBRAIN_CMD" ]; then
        ln -sf "$MEMBRAIN_CMD" "$COMMAND_LINK_DIR/membrain"
        log_success "Symlinked membrain → $COMMAND_LINK_DIR/membrain"
    fi

    # Add to PATH if needed
    if ! echo "$PATH" | tr ':' '\n' | grep -q "^$HOME/.local/bin$"; then
        SHELL_CONFIG=""
        if [[ "$SHELL" == *"zsh"* ]]; then
            SHELL_CONFIG="$HOME/.zshrc"
        elif [[ "$SHELL" == *"bash"* ]]; then
            SHELL_CONFIG="$HOME/.bashrc"
            [ ! -f "$SHELL_CONFIG" ] && SHELL_CONFIG="$HOME/.bash_profile"
        fi

        if [ -n "$SHELL_CONFIG" ]; then
            touch "$SHELL_CONFIG" 2>/dev/null || true
            if ! grep -q '\.local/bin' "$SHELL_CONFIG" 2>/dev/null; then
                echo "" >> "$SHELL_CONFIG"
                echo "# MemBrain — ensure ~/.local/bin is on PATH" >> "$SHELL_CONFIG"
                echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$SHELL_CONFIG"
                log_success "Added ~/.local/bin to PATH in $SHELL_CONFIG"
            fi
        fi
    fi
}

# ============================================================================
# Docker Compose deployment
# ============================================================================
setup_docker() {
    if [ "$SKIP_DOCKER" = true ]; then
        return 0
    fi

    cd "$INSTALL_DIR"
    echo ""
    echo -e "${CYAN}${BOLD}── Docker Deployment ──${NC}"
    echo ""

    log_info "Starting Docker Compose services..."
    echo ""
    echo "  Services: PostgreSQL + Redis + Qdrant + Neo4j + API + Worker + Beat"
    echo ""

    if prompt_yes_no "Start Docker Compose now?" "yes"; then
        docker compose up -d
        echo ""
        log_info "Waiting for services to be ready..."
        sleep 10

        # Health check
        if curl -sf http://localhost:8000/api/v1/health > /dev/null 2>&1; then
            log_success "API server is healthy at http://localhost:8000"
        else
            log_warn "API server not ready yet (may need more time)"
            log_info "Check logs: docker compose logs api"
        fi
    else
        log_info "Skipping Docker startup"
        log_info "To start later: cd $INSTALL_DIR && docker compose up -d"
    fi
}

# ============================================================================
# Print completion message
# ============================================================================
print_completion() {
    echo ""
    echo -e "${GREEN}${BOLD}┌─────────────────────────────────────────────────────────┐${NC}"
    echo -e "${GREEN}${BOLD}│           🧠 MemBrain Installation Complete!               │${NC}"
    echo -e "${GREEN}${BOLD}└─────────────────────────────────────────────────────────┘${NC}"
    echo ""
    echo "  Install directory: $INSTALL_DIR"
    echo "  Configuration:     $INSTALL_DIR/.env"
    echo ""
    echo "  Quick start:"
    echo ""

    if [ "$SKIP_DOCKER" = false ]; then
        echo "    # Start all services"
        echo "    cd $INSTALL_DIR && docker compose up -d"
        echo ""
        echo "    # Check health"
        echo "    curl http://localhost:8000/api/v1/health"
        echo ""
        echo "    # API docs"
        echo "    open http://localhost:8000/docs"
    fi

    if [ "$USE_VENV" = true ]; then
        echo ""
        echo "    # CLI usage"
        echo "    source $INSTALL_DIR/.venv/bin/activate"
        echo "    membrain --version"
        echo "    membrain service health"
        echo "    membrain memory add 'Hello MemBrain!'"
        echo "    membrain memory search 'Hello'"
    fi

    echo ""
    echo "  Python SDK:"
    echo "    from membrain_sdk import MemBrainClient"
    echo '    client = MemBrainClient("http://localhost:8000")'
    echo '    await client.remember(text="Hello!")'
    echo '    results = await client.recall(query="Hello")'
    echo ""
    echo "  Documentation: $INSTALL_DIR/docs/"
    echo "  GitHub: https://github.com/honey1000001001/membrain"
    echo ""
}

# ============================================================================
# Main
# ============================================================================
main() {
    print_banner

    detect_os
    install_uv
    check_python
    check_git
    check_docker

    echo ""
    echo -e "${CYAN}${BOLD}── Installation ──${NC}"
    echo ""

    clone_or_update_repo
    setup_venv
    setup_env
    setup_path
    setup_docker
    print_completion
}

main
