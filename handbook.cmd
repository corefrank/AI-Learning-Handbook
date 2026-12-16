@echo off
setlocal
cd /d "%~dp0"
if exist ".runtime\node.exe" set "PATH=%CD%\.runtime;%PATH%"
if exist ".runtime\package\bin\npm-cli.js" (
  node .runtime\package\bin\npm-cli.js %*
) else (
  call npm.cmd %*
)
exit /b %errorlevel%
