@echo off
timeout /t 30 /nobreak >nul
C:\ProgramData\anaconda3\envs\mappo\python.exe c:\holo\check_log.py c:\holo\inverse_v3_log.txt
