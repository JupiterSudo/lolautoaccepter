# LoL auto-accept

1. Create and activate a venv, then install deps:

   ```bash
   python -m venv lolacceptorVenv
   lolacceptorVenv\Scripts\activate
   pip install -r requirements.txt
   ```

2. When the queue pops, **screenshot the Accept button** (e.g. Win+Shift+S) and save it as `image.png` in this folder.

sends a notification via mqtt to home assistant to notify user


3. Run `launch.bat` or `python lol_auto_accept.py`.
