import socketio

sio = socketio.AsyncServer(
    async_mode="asgi", 
    cors_allowed_origins="*"
)

socket_app = socketio.ASGIApp(sio, socketio_path="")

@sio.event
async def connect(sid, environ):
    print(f"WebSocket Client Connected: {sid}")

@sio.event
async def disconnect(sid):
    print(f"WebSocket Client Disconnected: {sid}")
