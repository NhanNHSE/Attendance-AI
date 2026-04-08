#!/bin/bash
# ===========================================
# DeepStream Setup Script for Jetson
# ===========================================
# Chạy 1 lần để build và khởi động toàn bộ services

set -e

echo "=========================================="
echo "   iCare DeepStream Setup"
echo "   Platform: Jetson AGX Xavier"
echo "=========================================="

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo ""
echo -e "${YELLOW}[1/4] Building DeepStream container...${NC}"
docker-compose build deepstream

echo ""
echo -e "${YELLOW}[2/4] Starting infrastructure services...${NC}"
docker-compose up -d db redis qdrant minio

echo ""
echo -e "${YELLOW}[3/4] Waiting for services to be healthy...${NC}"
sleep 10

echo ""
echo -e "${YELLOW}[4/4] Starting web and DeepStream...${NC}"
docker-compose up -d web
sleep 5
docker-compose up -d deepstream

echo ""
echo -e "${GREEN}✅ Setup complete!${NC}"
echo ""
echo "View logs:"
echo "  docker logs -f attendance_deepstream"
echo ""
echo "Monitor Redis queue:"
echo "  docker exec attendance_redis redis-cli LLEN icare:frames"
echo ""
echo "Stop all:"
echo "  ./stop.sh"
