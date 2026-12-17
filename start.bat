@echo off
rem Starts Granulo and opens it in the browser. Close this window (or press Ctrl+C) to stop it.
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  echo Granulo needs uv, which installs Python and the packages for you. Install it from
  echo https://docs.astral.sh/uv/getting-started/installation/ then run this file again.
  pause
  exit /b 1
)
echo Starting Granulo. The first start installs Python and the packages: it takes a few minutes.
uv run granulo serve --open
pause
