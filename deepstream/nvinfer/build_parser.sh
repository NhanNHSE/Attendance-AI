#!/bin/bash
# ============================================
# Build script for DeepStream-Yolo custom parser
# ============================================
# Run this script on Jetson AGX Xavier
#
# Prerequisites:
#   - DeepStream SDK 6.3 installed
#   - JetPack 5.1.3
#   - CUDA 11.4
#
# Usage:
#   chmod +x build_parser.sh
#   ./build_parser.sh

set -e

echo "============================================"
echo "Building DeepStream-Yolo Custom Parser"
echo "============================================"

# Check if DeepStream is installed
if [ ! -d "/opt/nvidia/deepstream/deepstream-6.3" ]; then
    echo "ERROR: DeepStream 6.3 not found at /opt/nvidia/deepstream/deepstream-6.3"
    echo "Please install DeepStream SDK first"
    exit 1
fi

# Set environment
export CUDA_VER=11.4
export DEEPSTREAM_PATH=/opt/nvidia/deepstream/deepstream-6.3

# Directory setup
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PARSER_DIR="$SCRIPT_DIR/nvdsinfer_custom_impl_Yolo"

# Clone DeepStream-Yolo if not exists
if [ ! -d "$SCRIPT_DIR/DeepStream-Yolo" ]; then
    echo "Cloning DeepStream-Yolo repository..."
    cd "$SCRIPT_DIR"
    git clone https://github.com/marcoslucianops/DeepStream-Yolo.git
fi

# Copy parser source
if [ ! -d "$PARSER_DIR" ]; then
    echo "Copying parser source files..."
    cp -r "$SCRIPT_DIR/DeepStream-Yolo/nvdsinfer_custom_impl_Yolo" "$PARSER_DIR"
fi

# Build parser
echo "Building custom parser..."
cd "$PARSER_DIR"

# Clean previous build
make clean || true

# Build
make -j$(nproc)

if [ -f "libnvdsinfer_custom_impl_Yolo.so" ]; then
    echo "============================================"
    echo "Build successful!"
    echo "Parser library: $PARSER_DIR/libnvdsinfer_custom_impl_Yolo.so"
    echo "============================================"
else
    echo "Build failed!"
    exit 1
fi

echo ""
echo "Next steps:"
echo "1. Update config_infer_primary_yolov11.txt if needed"
echo "2. Run: python3 stream_manager_nvinfer.py"
