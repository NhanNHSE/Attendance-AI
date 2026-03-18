import io
import torch
import warnings
import soundfile as sf
import numpy as np
from typing import List
from transformers import pipeline
from logger import logger

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


class WhisperTranscriber:
    def __init__(
        self,
        model_name: str = "doof-ferb/whisper-tiny-vi",
        dtype: torch.dtype = None,
        batch_size: int = 4,
        chunk_length: int = 20,
        stride_length: int = 5,
        language: str = "vi"
    ):
        self._pipe = None
        self.model_name = model_name
        self.batch_size = batch_size
        self.chunk_length = chunk_length
        self.stride_length = stride_length
        self.language = language

        self.device = 0 if torch.cuda.is_available() else -1
        self.dtype = dtype if dtype is not None else (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )

    # ================= LOAD =================

    def _load_pipeline(self):
        if self._pipe is None:
            logger.info("🔄 Loading Whisper model...")
            self._pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_name,
                device=self.device,
                torch_dtype=self.dtype,
                batch_size=self.batch_size,
            )
            logger.info(f"✅ Whisper model load thành công (batch_size={self.batch_size})")
        return self._pipe

    # ================= CORE UTILS =================

    def _bytes_to_audio_array(self, wav_data: bytes):
        """Convert WAV bytes → format chuẩn cho Whisper"""
        audio, sr = sf.read(io.BytesIO(wav_data))

        # stereo -> mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)

        # convert float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)


        return audio  # ⚠️ bạn đang dùng array trực tiếp (đúng với code bạn test)

    # ================= SINGLE =================

    def transcribe_file(self, audio_path: str) -> str:
        pipe = self._load_pipeline()

        with torch.inference_mode():
            result = pipe(
                audio_path,
                chunk_length_s=self.chunk_length,
                stride_length_s=self.stride_length,
                batch_size=1,
                generate_kwargs={"language": self.language},
            )

        return result["text"].strip()

    def transcribe_bytes(self, wav_data: bytes) -> str:
        pipe = self._load_pipeline()

        audio_array = self._bytes_to_audio_array(wav_data)

        with torch.inference_mode():
            result = pipe(
                audio_array,  # ✅ numpy array
                chunk_length_s=self.chunk_length,
                stride_length_s=self.stride_length,
                batch_size=1,
                generate_kwargs={"language": self.language},
            )

        return result["text"].strip()

    # ================= BATCH =================

    def transcribe_files(self, audio_paths: List[str]) -> List[str]:
        if not audio_paths:
            return []

        pipe = self._load_pipeline()

        with torch.inference_mode():
            results = pipe(
                audio_paths,
                chunk_length_s=self.chunk_length,
                stride_length_s=self.stride_length,
                batch_size=self.batch_size,
                generate_kwargs={"language": self.language},
            )

        return [r["text"].strip() for r in results]

    def transcribe_bytes_batch(self, wav_data_list: List[bytes]) -> List[str]:
        if not wav_data_list:
            return []

        pipe = self._load_pipeline()

        inputs = []
        valid_idx = []

        # convert từng audio (có try để tránh crash cả batch)
        for i, data in enumerate(wav_data_list):
            try:
                audio_array = self._bytes_to_audio_array(data)
                inputs.append(audio_array)
                valid_idx.append(i)
            except Exception as e:
                logger.error(f"❌ Decode lỗi audio index={i}: {e}")

        if not inputs:
            return [""] * len(wav_data_list)

        with torch.inference_mode():
            results = pipe(
                inputs,
                chunk_length_s=self.chunk_length,
                stride_length_s=self.stride_length,
                batch_size=self.batch_size,
                generate_kwargs={"language": self.language},
            )

        # map lại đúng vị trí ban đầu
        outputs = [""] * len(wav_data_list)
        for idx, res in zip(valid_idx, results):
            outputs[idx] = res["text"].strip()

        return outputs
