@echo off
REM Push to GitHub using Python script
REM This batch file is invoked directly by cmd.exe

C:\ProgramData\anaconda3\envs\mappo\python.exe c:\holo\github_push.py

echo.
echo Script finished. Check the repository at https://github.com/starpacker/holo
pause