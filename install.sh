#!/bin/bash

# Wheel is never depended on, but always needed. MulticoreTSNE requires lower CMake version
pip install wheel cmake==3.18.4

# Initialize and update git submodules
echo "Initializing git submodules..."
git submodule update --init --recursive

# Check if calvin_env/tacto exists before trying to install it
if [ -d "calvin_env/tacto" ]; then
    echo "Installing tacto..."
    cd calvin_env/tacto
    pip install -e .
    cd ../..
else
    echo "Warning: calvin_env/tacto directory not found, skipping tacto installation"
fi

# Install calvin_env if it exists and has setup files
if [ -d "calvin_env" ] && ([ -f "calvin_env/setup.py" ] || [ -f "calvin_env/pyproject.toml" ]); then
    echo "Installing calvin_env..."
    cd calvin_env
    pip install -e .
    cd ..
else
    echo "Warning: calvin_env setup files not found, skipping calvin_env installation"
fi

# Install calvin_models
if [ -d "calvin_models" ] && ([ -f "calvin_models/setup.py" ] || [ -f "calvin_models/pyproject.toml" ]); then
    echo "Installing calvin_models..."
    cd calvin_models
    pip install -e .
    cd ..
else
    echo "Error: calvin_models setup files not found"
    exit 1
fi
