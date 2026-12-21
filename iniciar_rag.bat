@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo   Sistema RAG Local com Ollama - Interface Web (Flask)
echo ========================================================
echo.

set "PYTHON_EXE="
if exist "%LOCALAPPDATA%\Python\pythoncore-3.15-64\python.exe" (
    set "PYTHON_EXE=%LOCALAPPDATA%\Python\pythoncore-3.15-64\python.exe"
) else if exist "%LOCALAPPDATA%\Python\bin\python.exe" (
    set "PYTHON_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
) else (
    where python >nul 2>nul && set "PYTHON_EXE=python"
)

if "%PYTHON_EXE%"=="" (
    echo [ERRO] Nao foi possivel encontrar o Python instalado neste computador.
    pause
    exit /b 1
)

echo A verificar se o servidor Ollama esta ativo...
ollama list >nul 2>nul
if errorlevel 1 (
    echo [AVISO] Nao foi possivel contactar o Ollama. Certifica-te de que o Ollama esta aberto.
    echo.
)

echo A iniciar a aplicacao web em http://127.0.0.1:5000 ...
echo (A primeira execucao indexa os PDFs da pasta docs/ e guarda em cache.)
echo.

start "" cmd /c "timeout /t 2 >nul & start http://127.0.0.1:5000"
"%PYTHON_EXE%" app.py

pause
