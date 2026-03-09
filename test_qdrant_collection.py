from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

def test_qdrant_connection():
    try:
        # Thay host và port theo server của bạn
        client = QdrantClient(
            host="192.168.1.40",   # hoặc IP server
            port=6333,
            # api_key= "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.2O2uo3bJdcDOPfuhydrBw2Tt04hC-j4XCYD13GE4FW0"
                       # default HTTP port của Qdrant
        )
        collections = client.get_collections()
        print("✅ Kết nối thành công!")
        print("📦 Danh sách collections:")

        if collections.collections:
            for col in collections.collections:
                print(f" - {col.name}")
        else:
            print(" (Chưa có collection nào)")

    except Exception as e:
        print("❌ Kết nối thất bại:")
        print(e)


if __name__ == "__main__":
    test_qdrant_connection()