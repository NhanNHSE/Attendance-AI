from cryptography.fernet import Fernet
from core.config import settings
from logger import logger

try:
    cipher_suite = Fernet(settings.DATA_ENCRYPTION_KEY)
except Exception as e:
    logger.error(f"CRITICAL ERROR: Invalid DATA_ENCRYPTION_KEY. {e}")
    raise e

def encrypt_password(plain_password: str) -> str:
    if not plain_password:
        return ""

    return cipher_suite.encrypt(plain_password.encode('utf-8')).decode('utf-8')

def decrypt_password(encrypted_password: str) -> str:
    if not encrypted_password:
        return ""
    try:
        return cipher_suite.decrypt(encrypted_password.encode('utf-8')).decode('utf-8')
    except Exception as e:
        logger.error(f"Error decrypting password: {e}") 
        return ""