@echo off
chcp 65001 >nul
setlocal

REM 设置变量
set "SCRIPT_NAME=main.py"
set "REQ_FILE=requirements.txt"
set "VENV_DIR=venv"

REM 检查是否已安装 Python
where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python。
    pause
    exit /b
)

echo 正在创建虚拟环境...

REM 创建虚拟环境
python -m venv "%VENV_DIR%"

REM 检查虚拟环境是否成功创建
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [错误] 虚拟环境创建失败！
    pause
    exit /b
)

REM 激活虚拟环境
call "%VENV_DIR%\Scripts\activate.bat"

REM 升级 pip
python -m pip install --upgrade pip

REM 安装依赖
if exist "%REQ_FILE%" (
    echo 正在安装依赖...
    pip install -r "%REQ_FILE%"
) else (
    echo [警告] 未找到 %REQ_FILE%，跳过依赖安装。
)

REM 检查主程序是否存在
if not exist "%SCRIPT_NAME%" (
    echo [错误] 未找到主脚本：%SCRIPT_NAME%
    pause
    exit /b
)

REM 运行主程序
echo 正在运行脚本：%SCRIPT_NAME%
python "%SCRIPT_NAME%"

pause