# Le serveur commun de Jaris (jaris/centre.py) sur une machine gratuite de Hugging Face : 2 processeurs, 16 Go de mémoire.
FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/hf PYTHONUNBUFFERED=1 PYTHONUTF8=1
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
EXPOSE 7860
CMD ["python", "demarre.py"]
