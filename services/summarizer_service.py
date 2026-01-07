from pathlib import Path
from openai import AzureOpenAI
from core.config import settings
from utils.text_util import load_text, save_transcript, load_json
from utils.log_util import save_response

PROMPT_PATH = "core/model_zoo/prompts/summary.json"
PROMPT_PATH = "/workspace/icare_ai_edge/core/model_zoo/prompts/summary.json"
_summary_prompt = load_json(PROMPT_PATH)

def _get_client() -> AzureOpenAI:
    return AzureOpenAI(
        api_key=settings.AZURE_OPENAI_API_KEY,
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_version=settings.AZURE_OPENAI_API_VERSION,
    )

def clean_transcript(input_txt: str, meeting_id: str, transcript_base_path: str) -> str:
    raw_text = load_text(input_txt)
    if not raw_text:
        raise ValueError("Transcript is empty")

    system_prompt = (
        "Bạn là hệ thống sửa lỗi chính tả và câu cú cho văn bản speech-to-text tiếng Việt. "
        "Chỉ sửa lỗi chính tả, dấu câu và câu bị đứt gãy. "
        "KHÔNG tóm tắt, KHÔNG thêm nội dung, KHÔNG thay đổi ý nghĩa. "
        "Xuất ra TOÀN BỘ văn bản đã sửa."
    )

    client = _get_client()
    response = client.chat.completions.create(
        model=settings.AZURE_GPT4O_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": raw_text}
        ],
        temperature=0.1,
        max_tokens=8192
    )

    save_response(task="clean_text", meeting_id=meeting_id, response=response.model_dump())

    fixed_text = response.choices[0].message.content.strip()

    return save_transcript(
        meeting_id=f"{meeting_id}_clean",
        text=fixed_text,
        base_path=transcript_base_path
    )

def summarize_meeting(input_txt: str, meeting_id: str, summary_base_path: str) -> str:
    text = load_text(input_txt)
    if not text:
        raise ValueError("Input text is empty")

    p = _summary_prompt

    prompt = f"""
{p['role']}

{p['instruction']}

YÊU CẦU ĐỊNH DẠNG ĐẦU RA:
{p['output_format']}

VĂN BẢN:
{text}
""".strip()

    client = _get_client()
    response = client.chat.completions.create(
        model=settings.AZURE_GPT4O_DEPLOYMENT,
        messages=[
            {"role": "system", "content": "Bạn là hệ thống tạo biên bản họp."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=4096,
    )

    save_response(task="summary", meeting_id=meeting_id, response=response.model_dump())

    summary = response.choices[0].message.content.strip()

    return save_transcript(meeting_id=meeting_id, text=summary, base_path=summary_base_path)