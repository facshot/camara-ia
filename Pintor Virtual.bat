@echo off
cd /d "%~dp0"
title Pintor Virtual
echo Iniciando Pintor Virtual...
echo (cerra esta ventana o presiona Q en el video para salir)
py -3.11 virtual_painter.py
if errorlevel 1 (
    echo.
    echo Hubo un error. Revisa el mensaje de arriba.
    pause
)
