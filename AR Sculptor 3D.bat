@echo off
cd /d "%~dp0"
title AR Sculptor 3D
echo Iniciando AR Sculptor 3D...
echo (Q en la ventana para salir)
py -3.11 main3d.py
if errorlevel 1 (
    echo.
    echo Hubo un error. Revisa el mensaje de arriba.
    pause
)
