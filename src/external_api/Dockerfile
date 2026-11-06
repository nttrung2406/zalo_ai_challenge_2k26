# API mode image: the pipeline calls a hosted LLM (Gemini, or Claude when ANTHROPIC_API_KEY is set).
# Build from the repository root:  docker build -f src/external_api/Dockerfile -t datamate-api .
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY README.md ./
# API keys are NOT baked into the image: they are passed at run time (--env-file .env or -e api_token_gg_stu=...).
ENV DM_PROVIDER=api DM_CACHE=/cache
ENTRYPOINT ["bash", "/app/src/external_api/predict.sh"]
