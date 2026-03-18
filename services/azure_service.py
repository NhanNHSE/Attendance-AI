import re
from typing import List

from core.clients import AZURE_CLIENT
from core.config import settings
from logger import logger


MAX_CHECK_TOKENS = 300
MIN_OVERLAP = 5
MAP_MAX_TOKENS = 2048
REDUCE_MAX_TOKENS = 4096

# sửa lỗi chính tả
def correct_each_chunk(text: str) -> str:
    system_prompt = (
        "Bạn là hệ thống chỉnh sửa transcript cuộc họp lấy từ model text2speech.\n\n"
        "NHIỆM VỤ:\n"
        "- Sửa lỗi chính tả\n"
        "- Với phiên âm từ viết tắt thì sửa lại thành cụm từ đầy đủ\n"
        "- Thêm dấu câu hợp lý\n"
        "- Viết hoa đúng chuẩn, thêm vào các chữ viết hoa nếu hợp lý\n"
        "- Không được thêm nội dung mới\n"
        "- Không được tóm tắt\n"
        "- Không được thay đổi ý nghĩa\n"
        "- KHÔNG thay đổi độ dài nội dung\n"
        "- KHÔNG bỏ bất kỳ thông tin nào\n"
        "- KHÔNG viết lại theo cách khác\n"
    )

    try:
        response = AZURE_CLIENT.chat.completions.create(
            model=settings.AZURE_GPT4O_DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            temperature=0,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error in correct_each_chunk: {e}")
        return text


def normalize(text: str) -> str:
    lines = text.split("\n")
    cleaned = []
    seen = set()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line in seen:
            continue

        seen.add(line)
        cleaned.append(line)

    return "\n".join(cleaned)


def tokenize(text: str):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def find_word_overlap(tokens_a, tokens_b):
    tail = tokens_a[-MAX_CHECK_TOKENS:]
    head = tokens_b[:MAX_CHECK_TOKENS]

    best_overlap = 0

    for i in range(len(tail)):
        k = 0
        while (
            i + k < len(tail)
            and k < len(head)
            and tail[i + k] == head[k]
        ):
            k += 1
        best_overlap = max(best_overlap, k)

    return best_overlap

def correct_spelling_errors(texts: List[str]) -> List[str]:
    results = []
    logger.info(f"Starting to correct spelling for {len(texts)} texts")

    for i, text in enumerate(texts):
        if not text.strip():
            continue
        logger.info(f"Correcting text {i+1}/{len(texts)}")
        corrected = correct_each_chunk(text)
        normalized = normalize(corrected)
        results.append(normalized)

    logger.info("Finished correcting spelling")
    return results


def merge_two_texts(text_a: str, text_b: str) -> str:
    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)

    overlap = find_word_overlap(tokens_a, tokens_b)

    if overlap < MIN_OVERLAP:
        overlap = 0

    logger.debug(f"Detected overlap tokens: {overlap}")

    # không overlap
    if overlap == 0:
        return text_a.rstrip() + " " + text_b.lstrip()

    # lấy đoạn overlap từ text_b
    overlap_text = " ".join(tokens_b[:overlap])

    pos = text_b.lower().find(overlap_text.lower())

    if pos == -1:
        return text_a.rstrip() + " " + text_b.lstrip()

    merged = text_a.rstrip() + text_b[pos + len(overlap_text):]

    return merged.strip()

def merge_texts(texts: List[str]) -> str:

    if not texts:
        return ""
    merged_text = texts[0].strip()
    for next_text in texts[1:]:
        merged_text = merge_two_texts(merged_text, next_text)

    return merged_text


# ________________________________________ summary ________________________________________


def map_summarize_chunks(chunks: List[str]):
    logger.info(f"MAP PHASE - {len(chunks)} chunks")

    summaries = []

    for idx, chunk in enumerate(chunks):
        logger.info(f"Summarizing chunk {idx + 1}/{len(chunks)}")

        try:
            response = AZURE_CLIENT.chat.completions.create(
                model=settings.AZURE_GPT4O_DEPLOYMENT,
                messages=[
                    {
                        "role": "system",
                        "content": """
                            Bạn là hệ thống tóm tắt nội dung cuộc họp.

                            Hãy trả kết quả dưới dạng Markdown.
                            Không suy diễn thêm thông tin.
                            """
                                            },
                                            {
                                                "role": "user",
                                                "content": f"""
                            Tóm tắt nội dung sau.

                            Trình bày Markdown với các mục:

                            ### Nội dung chính
                            ### Quyết định
                            ### Action items
                            ### Vấn đề tồn đọng

                            VĂN BẢN:
                            {chunk}
                            """
                    }
                ],
                temperature=0.2,
                max_tokens=MAP_MAX_TOKENS,
                timeout=60  # Add timeout
            )

            summaries.append(response.choices[0].message.content.strip())
        except Exception as e:
            logger.error(f"Error summarizing chunk {idx}: {e}")
            summaries.append(f"Error summarizing chunk {idx}")

    return summaries

def reduce_summaries(map_outputs: List[str]):
    logger.info("REDUCE PHASE")

    combined = "\n\n".join(map_outputs)

    try:
        response = AZURE_CLIENT.chat.completions.create(
            model=settings.AZURE_GPT4O_DEPLOYMENT,
            messages=[
                {
                    "role": "system",
                    "content": """
                            Bạn là hệ thống tổng hợp biên bản họp.

                            Hãy trả kết quả dưới dạng Markdown hoàn chỉnh.
                            Không trả JSON.
                            """
                                        },
                                        {
                                            "role": "user",
                                            "content": f"""
                            Dưới đây là các bản tóm tắt từng phần của một cuộc họp.

                            Hãy:
                            - Gộp lại thành một báo cáo hoàn chỉnh
                            - Loại bỏ trùng lặp
                            - Sắp xếp lại logic

                            Trình bày dưới dạng Markdown:

                            # Biên bản cuộc họp

                            ## 1. Mục tiêu
                            ## 2. Nội dung chính
                            ## 3. Quyết định
                            ## 4. Action items
                            ## 5. Vấn đề tồn đọng

                            CÁC BẢN TÓM TẮT:

                            {combined}
                            """
                }
            ],
            temperature=0.2,
            max_tokens=REDUCE_MAX_TOKENS,
            timeout=120  # Add timeout for reduce
        )

        final_markdown = response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error in reduce_summaries: {e}")
        final_markdown = "Error generating final summary"

    return final_markdown