# Submission image: zaic2026_datamate_ntrung:final  (Zalo AI Challenge 2026 - DataMate, docker submission guide)
#   docker build --platform linux/amd64 -t zaic2026_datamate_ntrung:final .
# Offline inference: vLLM serves the packaged Qwen3-14B; the pipeline (src/) runs in its own venv (/opt/app).
FROM vllm/vllm-openai:v0.10.1.1
ENTRYPOINT []
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_CACHE_DIR=1 NCCL_P2P_DISABLE=1 \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /code

# two-GPU init hang workaround from the guide (NCCL 2.26.2 -> 2.27.7)
RUN pip install --no-cache-dir --no-deps nvidia-nccl-cu12==2.27.7

# pipeline dependencies (pandas 3 / numpy 2.4) in a separate venv so vLLM's own pins stay untouched
COPY requirements.txt /code/requirements.txt
RUN python3 -m venv /opt/app && /opt/app/bin/pip install --no-cache-dir -r /code/requirements.txt

# large, rarely changing layers first
COPY models/ /code/models/
COPY train/ /code/training_code/data/train/
COPY training_code/ /code/training_code/
COPY predict.sh README.md /code/
COPY src/ /code/src/
RUN chmod +x /code/predict.sh && rm -rf /code/src/local /code/src/external_api
CMD ["bash", "/code/predict.sh"]
