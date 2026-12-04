@echo off
timeout /t 120 /nobreak >nul
C:\ProgramData\anaconda3\envs\mappo\python.exe c:\holo\check_log.py c:\holo\inverse_v2_origfwd_log.txt
