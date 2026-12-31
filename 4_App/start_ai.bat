@echo off
rem Start the local AI for the chat box. Keep this window open.
rem Change AI_DIR if the ai folder is somewhere else
set "AI_DIR=D:\deep pro\ai"
set "OLLAMA_MODELS=%AI_DIR%\models"
set OLLAMA_HOST=127.0.0.1:11434
set OLLAMA_NO_CLOUD=1
"%AI_DIR%\ollama.exe" serve
pause
