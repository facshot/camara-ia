@echo off
cd /d "%~dp0"
title ArquiTech
echo Iniciando ArquiTech...
echo (gestos para todo, Q en la ventana como salida de emergencia)
py -3.11 ArquiTech\main_arq.py
if errorlevel 1 (
    echo.
    echo Hubo un error. Revisa el mensaje de arriba.
    pause
)
