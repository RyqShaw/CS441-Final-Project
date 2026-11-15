#!/bin/bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo "Setup complete. Run with: source venv/bin/activate && python main.py"
