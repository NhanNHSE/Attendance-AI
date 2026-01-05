from pathlib import Path
from datetime import datetime
from openai import AzureOpenAI
from core.config import AppConfig
from utils.text_util import load_text, save_transcript, load_json

PROMPT_PATH = "core/prompt/summary.json"

_cfg = AppConfig()
_llm_cfg = _cfg.azure_gpt4o
_summary_prompt = load_json(PROMPT_PATH)

def _get_client() -> AzureOpenAI:
    return AzureOpenAI(
        api_key=_llm_cfg.api_key,
        azure_endpoint=_llm_cfg.endpoint,
        api_version=_llm_cfg.api_version,
    )

# def _debug_prompt(tag: str, system_prompt: str, user_prompt: str):
#     debug_dir = Path("debug")
#     debug_dir.mkdir(exist_ok=True)

#     ts = datetime.now().strftime("%Y%m%d_%H%M%S")
#     file_path = debug_dir / f"{tag}_{ts}.txt"

#     content = f"""
# ===== SYSTEM PROMPT =====
# {system_prompt}

# ===== USER PROMPT =====
# {user_prompt}
# """.strip()

#     file_path.write_text(content, encoding="utf-8")

def clean_transcript(
    input_txt: str,
    meeting_id: str,
    transcript_base_path: str
) -> str:
    raw_text = load_text(input_txt)
    if not raw_text:
        raise ValueError("Transcript is empty")

    system_prompt = (
        "Bạn là hệ thống sửa lỗi chính tả và câu cú cho văn bản speech-to-text tiếng Việt. "
        "Chỉ sửa lỗi chính tả, dấu câu và câu bị đứt gãy. "
        "KHÔNG tóm tắt, KHÔNG thêm nội dung, KHÔNG thay đổi ý nghĩa. "
        "Xuất ra TOÀN BỘ văn bản đã sửa."
    )

    # _debug_prompt(
    #     tag="fix_transcript",
    #     system_prompt=system_prompt,
    #     user_prompt=raw_text
    # )

    client = _get_client()
    response = client.chat.completions.create(
        model=_llm_cfg.deployment,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": raw_text}
        ],
        temperature=0.1,
        max_tokens=8192
    )

    fixed_text = response.choices[0].message.content.strip()

    return save_transcript(
        meeting_id=f"{meeting_id}_clean",
        text=fixed_text,
        base_path=transcript_base_path
    )

def summarize_meeting(
    input_txt: str,
    meeting_id: str,
    summary_base_path: str
) -> str:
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

    # _debug_prompt(
    #     tag="summarize_meeting",
    #     system_prompt="Bạn là hệ thống tạo biên bản họp.",
    #     user_prompt=prompt
    # )

    client = _get_client()
    response = client.chat.completions.create(
        model=_llm_cfg.deployment,
        messages=[
            {"role": "system", "content": "Bạn là hệ thống tạo biên bản họp."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=4096,
    )

    summary = response.choices[0].message.content.strip()

    return save_transcript(
        meeting_id=meeting_id,
        text=summary,
        base_path=summary_base_path
    )
