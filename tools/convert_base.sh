#!/bin/bash
# Convert Qwen3.5-0.8B-Base HF safetensors -> BF16 GGUF, with RSS watchdog.
unset PYTHONPATH
cd /Volumes/Backup/Development/small-ai || exit 1
mkdir -p out
LIMIT_KB=$((6*1024*1024))   # 6 GB hard RSS ceiling

nice -n 20 .venv/bin/python /Volumes/Backup/Development/llama.cpp/convert_hf_to_gguf.py \
  /Volumes/Backup/lmstudio/models/Qwen \
  --outfile out/Qwen3.5-0.8B-Base-BF16-conv.gguf --outtype bf16 > out/convert.log 2>&1 &
PID=$!
PEAK=0
while kill -0 "$PID" 2>/dev/null; do
  R=$(ps -o rss= -p "$PID" 2>/dev/null | tr -d ' ')
  if [ -n "$R" ]; then
    [ "$R" -gt "$PEAK" ] && PEAK=$R
    if [ "$R" -gt "$LIMIT_KB" ]; then echo "WATCHDOG_KILL ${R}KB"; kill -9 "$PID"; fi
  fi
  sleep 1
done
wait "$PID"; RC=$?
echo "exit=$RC peak_rss=$((PEAK/1024))MB"
echo "--- log tail ---"
tail -12 out/convert.log
echo "--- output ---"
ls -lh out/*.gguf 2>/dev/null
