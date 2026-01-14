#!/bin/bash
# ===========================================
# Monitor DeepStream & Redis Queue
# ===========================================

echo "📊 Monitoring DeepStream..."
echo "Press Ctrl+C to exit"
echo "=========================================="

while true; do
    # Get queue length
    QUEUE_LEN=$(docker exec attendance_redis redis-cli LLEN icare:frames 2>/dev/null || echo "N/A")
    
    # Get container status
    DS_STATUS=$(docker inspect -f '{{.State.Status}}' attendance_deepstream 2>/dev/null || echo "not running")
    
    # Get last log line
    LAST_LOG=$(docker logs attendance_deepstream 2>&1 | tail -1)
    
    clear
    echo "=========================================="
    echo "   DeepStream Monitor"
    echo "=========================================="
    echo ""
    echo "📦 Container: $DS_STATUS"
    echo "📊 Redis Queue: $QUEUE_LEN messages"
    echo ""
    echo "📝 Last log:"
    echo "   $LAST_LOG"
    echo ""
    echo "=========================================="
    echo "Press Ctrl+C to exit"
    
    sleep 2
done
