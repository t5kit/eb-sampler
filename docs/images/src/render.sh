#!/bin/sh
# Renders the README images with headless Chrome. Run from this directory.
set -e
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
shot() { "$CHROME" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor="$4" \
  --window-size="$2,$3" --screenshot="../$1.png" "file://$PWD/$1.html" 2>/dev/null; }
shot banner 1280 340 2
shot how-it-works 1200 730 2
shot social-preview 1280 640 1
