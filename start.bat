@echo off
setlocal
cd /d "%~dp0"
if exist ".runtime\node.exe" set "PATH=%CD%\.runtime;%PATH%"
where node >nul 2>&1 || (echo Please install Node.js 22 or later. & pause & exit /b 1)
if not exist "node_modules\.bin\vitepress.cmd" (
  if exist ".runtime\package\bin\npm-cli.js" (
    node .runtime\package\bin\npm-cli.js ci
  ) else (
    call npm.cmd ci
  )
  if errorlevel 1 (pause & exit /b 1)
)
call node_modules\.bin\vitepress.cmd dev docs --host 127.0.0.1 --open
if errorlevel 1 pause
