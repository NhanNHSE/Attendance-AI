from pathlib import Path
from openai import AzureOpenAI
from core.config import settings
from utils.text_util import load_text, save_transcript
from utils.log_util import save_response

def _get_client() -> AzureOpenAI:
    return AzureOpenAI(
        api_key=settings.AZURE_OPENAI_API_KEY,
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_version=settings.AZURE_OPENAI_API_VERSION,
    )

def merge_texts(input_folder: str, meeting_id: str, output_base_path: str, *, file_ext: str = ".txt",) -> str:
    folder = Path(input_folder)
    if not folder.exists() or not folder.is_dir():
        raise NotADirectoryError(f"Invalid folder: {input_folder}")

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() == file_ext
    )
    if not files:
        raise ValueError(f"No '{file_ext}' files found in {input_folder}")

    texts = []
    for p in files:
        content = load_text(str(p))
        if content:
            texts.append(
                f"--- FILE: {p.name} ---\n{content}"
            )

    if not texts:
        raise ValueError("All input text files are empty")

    merged_input = "\n\n".join(texts)

    system_prompt = (
        "Bạn là hệ thống gộp văn bản THUẦN TUÝ.\n\n"
        "NHIỆM VỤ DUY NHẤT:\n"
        "- Gộp nội dung từ nhiều file văn bản thành MỘT văn bản duy nhất\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "- KHÔNG tóm tắt\n"
        "- KHÔNG rút gọn\n"
        "- KHÔNG diễn giải\n"
        "- KHÔNG thay đổi độ dài nội dung\n"
        "- KHÔNG bỏ bất kỳ thông tin nào\n"
        "- KHÔNG thêm nội dung mới\n"
        "- KHÔNG viết lại theo cách khác\n\n"
        "YÊU CẦU XUẤT RA:\n"
        "- Xuất ra TOÀN BỘ nội dung đã gộp\n"
        "- Giữ nguyên câu chữ gốc\n"
        "- Chỉ loại bỏ các đoạn TRÙNG LẶP 100% (nếu có)\n"
        "- KHÔNG thêm tiêu đề, KHÔNG thêm nhận xét"
    )

    client = _get_client()
    response = client.chat.completions.create(
        model=settings.AZURE_GPT4O_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": merged_input},
        ],
        temperature=0.1,
        max_tokens=8192,
    )

    save_response(task="merge", meeting_id=meeting_id, response=response.model_dump())

    merged_text = response.choices[0].message.content.strip()

    return save_transcript(
        meeting_id=f"{meeting_id}_merged",
        text=merged_text,
        base_path=output_base_path
    )