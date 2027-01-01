@echo off
setlocal

set TEMP=temp
call venv\Scripts\activate.bat

python app.py %*

pause
