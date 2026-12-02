@echo off
cd /d "%~dp0"
title Kalshi mortgage bot - PAPER TRADING
echo Starting the Kalshi mortgage bot (paper trading, no real money).
echo Leave this window open. Close it to stop the bot.
echo.
py paper_trade.py --loop
pause
