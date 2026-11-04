FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY predict.sh README.md ./
# The Gemini key is NOT baked into the image: pass it at run time with -e api_token_gg_stu=...
ENTRYPOINT ["bash", "/app/predict.sh"]
