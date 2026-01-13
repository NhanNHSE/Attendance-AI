#!/bin/bash
# ===========================================
# Start DeepStream Service
# ===========================================

echo "🎬 Starting DeepStream..."

# Check if Redis is running
if ! docker ps | grep -q attendance_redis; then
    echo "Starting Redis..."
    docker-compose up -d redis
    sleep 3
fi

# Check if Web is running
if ! docker ps | grep -q attendance_web; then
    echo "Starting Web API..."
    docker-compose up -d web
    sleep 5
fi

# Start DeepStream
docker-compose up -d deepstream

echo ""
echo "✅ DeepStream started!"
echo ""
echo "View logs: docker logs -f attendance_deepstream"
