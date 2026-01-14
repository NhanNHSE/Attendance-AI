#!/bin/bash
# ===========================================
# Stop DeepStream Service
# ===========================================

echo "🛑 Stopping DeepStream..."

docker-compose stop deepstream
docker-compose rm -f deepstream

echo "✅ DeepStream stopped!"
