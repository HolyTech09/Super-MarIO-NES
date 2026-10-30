@echo off
rem corrida completa de la exposicion: semilla 85, rescata a Peach sin perder vidas (27 de octubre de 2026)
rem no agregar --episodios ni --video: asi el boton Reiniciar repite la misma corrida
cd /d "%~dp0codigo"
"..\.venv\Scripts\python.exe" presentacion.py --corrida --estocastica --semilla 85
pause
