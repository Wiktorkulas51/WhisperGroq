import os
import threading
import tempfile
import queue
import time
import sys
import ctypes
import ctypes.wintypes as wintypes
import logging
import subprocess
from logging.handlers import RotatingFileHandler
import numpy as np
import sounddevice as sd
import soundfile as sf
import keyboard
import tkinter as tk
from tkinter import ttk
from tkinter import font as tkfont
from dotenv import load_dotenv
import pystray
from pystray import MenuItem as item
from PIL import Image, ImageDraw

# load environment variables from .env (if present)
load_dotenv()

try:
    from groq import Groq, RateLimitError
except Exception:
    Groq = None
    RateLimitError = Exception

API_KEY = os.getenv("GROQ_API_KEY")
HOTKEY = os.getenv("HOTKEY", "f9")  # default hotkey: F9 (press-and-hold)
LANGUAGE = os.getenv("LANGUAGE", "pl")

# audio defaults
SR = 44100
CHANNELS = 1

APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(APP_DIR, "whisper.log")


def setup_logging():
    handler = RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(process)d] %(levelname)s %(message)s"))
    logger = logging.getLogger("whispergroq")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    # pythonw has no console, so uncaught thread errors would otherwise vanish silently.
    def _thread_excepthook(args):
        logger.error("Unhandled error in thread %s", args.thread.name if args.thread else "?",
                     exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    threading.excepthook = _thread_excepthook
    return logger


log = setup_logging()

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.MapVirtualKeyW.restype = ctypes.c_uint
user32.MapVirtualKeyW.argtypes = [ctypes.c_uint, ctypes.c_uint]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
kernel32.CreateMutexW.restype = wintypes.HANDLE
kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
advapi32.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                         wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]

VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN = 0x10, 0x11, 0x12, 0x5B, 0x5C
# keyboard lib scan codes -> virtual keys whose physical state we can query.
# 541 is the synthetic left ctrl that Windows sends for AltGr (Polish layout).
MODIFIER_SCAN_TO_VKS = {29: (VK_CONTROL,), 541: (VK_CONTROL,), 56: (VK_MENU,),
                        42: (VK_SHIFT,), 54: (VK_SHIFT,), 91: (VK_LWIN, VK_RWIN), 92: (VK_LWIN, VK_RWIN)}
# The low-level hook sees a key before GetAsyncKeyState does, so only entries
# older than this are trusted to be stale.
STALE_KEY_MIN_AGE_S = 0.7

_mutex_handle = None


def acquire_single_instance():
    global _mutex_handle
    _mutex_handle = kernel32.CreateMutexW(None, False, "Local\\WhisperGroqSingleInstance")
    return ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS


def release_single_instance():
    global _mutex_handle
    if _mutex_handle:
        kernel32.CloseHandle(_mutex_handle)
        _mutex_handle = None


def is_vk_down(vk):
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def scan_code_vks(scan_code):
    if scan_code in MODIFIER_SCAN_TO_VKS:
        return MODIFIER_SCAN_TO_VKS[scan_code]
    if scan_code < 0:  # keyboard lib stores -vk when there is no scan code
        return (-scan_code,)
    vk = user32.MapVirtualKeyW(scan_code, 1)  # MAPVK_VSC_TO_VK
    return (vk,) if vk else ()


def clear_stale_pressed_keys():
    """Drop keys that the keyboard lib thinks are held but are physically up.

    Windows does not deliver key-up events to the hook on the lock screen,
    Ctrl+Alt+Del, UAC prompts or elevated windows. A leftover key makes the
    exact-match hotkey lookup fail forever, which is why Ctrl+Alt used to die
    until restart.
    """
    now = time.time()
    removed = []
    with keyboard._pressed_events_lock:
        for scan_code, event in list(keyboard._pressed_events.items()):
            if now - (event.time or now) < STALE_KEY_MIN_AGE_S:
                continue
            vks = scan_code_vks(scan_code)
            if vks and not any(is_vk_down(vk) for vk in vks):
                del keyboard._pressed_events[scan_code]
                keyboard._logically_pressed_keys.pop(scan_code, None)
                try:
                    keyboard._listener.active_modifiers.discard(scan_code)
                except AttributeError:
                    pass
                removed.append(f"{event.name}({scan_code})")
    if removed:
        log.warning("Cleared stale pressed keys: %s", ", ".join(removed))
    return removed


def foreground_is_unobservable():
    """True when the hook cannot see input: secure desktop or an elevated window."""
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return True
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    proc = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not proc:
        return True
    token = wintypes.HANDLE()
    try:
        if not advapi32.OpenProcessToken(proc, 0x0008, ctypes.byref(token)):  # TOKEN_QUERY
            return True
        elevation = wintypes.DWORD()
        size = wintypes.DWORD()
        ok = advapi32.GetTokenInformation(token, 20, ctypes.byref(elevation),  # TokenElevation
                                          ctypes.sizeof(elevation), ctypes.byref(size))
        return (not ok) or bool(elevation.value)
    finally:
        if token:
            kernel32.CloseHandle(token)
        kernel32.CloseHandle(proc)


class HotkeyWatchdog:
    """Keeps the global hotkey alive for long sessions.

    Every tick it clears stale keys. It also compares physical modifier
    presses with events seen by the hook; Windows silently removes a
    low-level hook that once responded too slowly, and the only reliable
    recovery is a fresh process.
    """

    TICK_S = 0.1
    STALE_SWEEP_S = 0.5
    HOOK_GRACE_S = 1.0
    MISSES_BEFORE_RESTART = 3
    HEARTBEAT_S = 1800

    def __init__(self, on_hook_dead, can_restart=lambda: True):
        self.on_hook_dead = on_hook_dead
        self.can_restart = can_restart
        self.last_hook_event = time.monotonic()
        self.hotkey_fired_count = 0
        self._misses = 0
        self._pending_press = None
        self._prev_down = False
        self._ignore_until = 0.0
        keyboard.hook(self._on_hook_event)

    def _on_hook_event(self, _event):
        self.last_hook_event = time.monotonic()

    def ignore_own_input(self, seconds=1.5):
        # keyboard.press_and_release injects keys the hook never reports,
        # so our own Ctrl+V paste must not count as a missed press.
        self._ignore_until = time.monotonic() + seconds
        self._pending_press = None

    def check_hook_alive(self):
        now = time.monotonic()
        down = any(is_vk_down(vk) for vk in (VK_CONTROL, VK_MENU, VK_SHIFT))
        if now < self._ignore_until:
            self._prev_down = down
            self._pending_press = None
            return
        if down and not self._prev_down and self._pending_press is None and not foreground_is_unobservable():
            self._pending_press = now
        self._prev_down = down

        if self._pending_press is not None and now - self._pending_press >= self.HOOK_GRACE_S:
            if self.last_hook_event >= self._pending_press - 0.3:
                self._misses = 0
            else:
                self._misses += 1
                log.warning("Hook missed a physical modifier press (%d/%d)", self._misses, self.MISSES_BEFORE_RESTART)
            self._pending_press = None

        if self._misses >= self.MISSES_BEFORE_RESTART and self.can_restart():
            log.error("Keyboard hook looks dead, restarting WhisperGroq")
            self._misses = 0
            self.on_hook_dead()

    def run(self):
        last_sweep = last_heartbeat = time.monotonic()
        while True:
            time.sleep(self.TICK_S)
            try:
                now = time.monotonic()
                if now - last_sweep >= self.STALE_SWEEP_S:
                    clear_stale_pressed_keys()
                    last_sweep = now
                self.check_hook_alive()
                if now - last_heartbeat >= self.HEARTBEAT_S:
                    log.info("Alive: hotkey fired %d times, last hook event %.0f s ago",
                             self.hotkey_fired_count, now - self.last_hook_event)
                    last_heartbeat = now
            except Exception:
                log.exception("Watchdog tick failed")

    def start(self):
        threading.Thread(target=self.run, name="hotkey-watchdog", daemon=True).start()


def restart_self():
    release_single_instance()
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    exe = sys.executable
    windowless = os.path.join(os.path.dirname(exe), "pythonw.exe")
    if os.path.basename(exe).lower() == "python.exe" and os.path.exists(windowless):
        exe = windowless
    subprocess.Popen([exe, os.path.abspath(__file__), "--silent"], creationflags=flags, cwd=APP_DIR)
    os._exit(0)


class Recorder:
    def __init__(self, samplerate=SR, channels=CHANNELS):
        self.sr = samplerate
        self.channels = channels
        self._frames = []
        self._rec_thread = None
        self._running = threading.Event()
        self.last_error = None
        self._started_event = threading.Event()

    def _callback(self, indata, frames, time_info, status):
        if status:
            print("Recording status:", status, file=sys.stderr)
        # copy because indata is reused by sounddevice
        self._frames.append(indata.copy())

    def start(self):
        self._frames = []
        self.last_error = None
        self._started_event.clear()
        self._running.set()
        def _run():
            try:
                with sd.InputStream(samplerate=self.sr, channels=self.channels, callback=self._callback):
                    # signal that the input stream opened successfully
                    self._started_event.set()
                    while self._running.is_set():
                        sd.sleep(100)
            except Exception as e:
                # capture any device/opening errors
                self.last_error = str(e)
                self._running.clear()

        self._rec_thread = threading.Thread(target=_run, daemon=True)
        self._rec_thread.start()

    def stop(self, outpath: str):
        self._running.clear()
        if self._rec_thread is not None:
            self._rec_thread.join()
        if self.last_error:
            raise RuntimeError(self.last_error)
        if not self._frames:
            raise RuntimeError("No audio recorded")
        data = np.concatenate(self._frames, axis=0)
        # ensure shape (n, channels)
        sf.write(outpath, data, self.sr)
        return outpath


# list of models: [Primary, Fallback]
MODELS = ["whisper-large-v3", "whisper-large-v3-turbo"]

def transcribe_with_groq(audio_path: str):
    if Groq is None:
        raise RuntimeError("Groq package not installed or failed to import")
    if not API_KEY:
        raise RuntimeError("Set GROQ_API_KEY environment variable first")

    client = Groq(api_key=API_KEY)
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    
    filename = os.path.basename(audio_path)
    primary_model = MODELS[0]
    
    try:
        print(f"Transcribing using primary model: {primary_model}")
        resp = client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=primary_model,
            temperature=0,
            language=LANGUAGE,
            response_format="verbose_json",
        )
    except Exception as e:
        # Check if it's a rate limit error (429)
        is_rate_limit = False
        if isinstance(e, RateLimitError):
            is_rate_limit = True
        elif "429" in str(e) or "rate limit" in str(e).lower():
            is_rate_limit = True
        
        if is_rate_limit and len(MODELS) > 1:
            fallback_model = MODELS[1]
            print(f"Rate limit hit on {primary_model}. Falling back to: {fallback_model}...")
            resp = client.audio.transcriptions.create(
                file=(filename, audio_bytes),
                model=fallback_model,
                temperature=0,
                language=LANGUAGE,
                response_format="verbose_json",
            )
        else:
            raise e

    # object shape depends on SDK; try common access patterns
    if hasattr(resp, "text"):
        return resp.text
    if isinstance(resp, dict):
        return resp.get("text") or resp.get("transcription") or str(resp)
    return str(resp)


class GUIManager:
    def __init__(self, on_cancel=None):
        self._queue = queue.Queue()
        self.root = tk.Tk()
        # keep the root window hidden; use Toplevel windows for status
        self.root.withdraw()
        self._window = None
        self._label = None
        self._mode = None
        self._font_obj = None
        self.on_cancel = on_cancel
        self._poll()

    def _poll(self):
        try:
            while True:
                cmd, arg = self._queue.get_nowait()
                try:
                    if cmd == "show":
                        self._do_show(arg)
                    elif cmd == "update":
                        self._do_update(arg)
                    elif cmd == "close":
                        self._do_close()
                except Exception as e:
                    print(f"GUI Error in {cmd}: {e}", file=sys.stderr)
        except queue.Empty:
            pass
        except Exception as e:
            print(f"Poll Error: {e}", file=sys.stderr)
        self.root.after(100, self._poll)

    def _do_show(self, text: str):
        # Simplified dark rounded text-only popup placed bottom-center.
        mode = "textpopup"
        body = text
        if isinstance(text, (tuple, list)) and len(text) > 1:
            mode, body = text[0], text[1]

        if self._window:
            self._do_update(text)
            return

        self._window = tk.Toplevel(self.root)
        try:
            self._window.overrideredirect(True)
        except Exception:
            pass
        self._window.wm_attributes("-topmost", True)

        transparent_key = "#123456"
        bg_color = "#222222"
        fg_color = "#ffffff"
        pad_x = 18
        pad_y = 10

        try:
            self._window.configure(bg=transparent_key)
        except Exception:
            pass

        font_obj = tkfont.Font(family=None, size=11)
        self._font_obj = font_obj # ensure it's available for updates
        
        # extra space for icons
        x_btn_width = 30 if mode == "record" else 0
        done_icon_width = 30 if mode == "done" else 0
        
        text_width = font_obj.measure(body)
        text_height = font_obj.metrics("linespace")
        
        width = text_width + pad_x * 2 + x_btn_width + done_icon_width
        height = text_height + pad_y * 2

        canvas = tk.Canvas(self._window, width=width, height=height, highlightthickness=0, bg=transparent_key)
        canvas.pack()
        self._canvas = canvas

        r = 12
        color = bg_color
        canvas.create_rectangle(r, 0, width - r, height, fill=color, outline=color)
        canvas.create_rectangle(0, r, width, height - r, fill=color, outline=color)
        canvas.create_oval(0, 0, 2 * r, 2 * r, fill=color, outline=color)
        canvas.create_oval(width - 2 * r, 0, width, 2 * r, fill=color, outline=color)
        canvas.create_oval(0, height - 2 * r, 2 * r, height, fill=color, outline=color)
        canvas.create_oval(width - 2 * r, height - 2 * r, width, height, fill=color, outline=color)

        # Draw done icon (green check)
        if mode == "done":
            canvas.create_oval(pad_x, height//2 - 10, pad_x + 20, height//2 + 10, fill="#4CAF50", outline="#4CAF50")
            canvas.create_text(pad_x + 10, height // 2, text="✓", fill="white", font=(None, 12, "bold"))
            text_x = pad_x + done_icon_width + text_width // 2
        else:
            text_x = (width - x_btn_width) // 2
            
        self._text_id = canvas.create_text(text_x, height // 2, text=body, fill=fg_color, font=font_obj)

        if mode == "record" and self.on_cancel:
            x_pos = width - 20
            x_id = canvas.create_text(x_pos, height // 2, text="✕", fill="#ff4444", font=(None, 12, "bold"))
            hit_area = canvas.create_rectangle(width - 40, 0, width, height, fill="#222222", outline="")
            canvas.tag_lower(hit_area, x_id)
            
            def _cancel_handler(e):
                if self.on_cancel:
                    self.on_cancel()
            
            canvas.tag_bind(x_id, "<Button-1>", _cancel_handler)
            canvas.tag_bind(hit_area, "<Button-1>", _cancel_handler)
            canvas.config(cursor="hand2")

        try:
            self._window.wm_attributes("-transparentcolor", transparent_key)
        except Exception:
            try:
                self._window.configure(bg=color)
            except Exception:
                pass

        self._window.update_idletasks()
        ws = self._window.winfo_screenwidth()
        hs = self._window.winfo_screenheight()
        x = (ws // 2) - (width // 2)
        y = hs - height - 60
        self._window.geometry(f"{width}x{height}+{x}+{y}")
        self._mode = mode
        self._window.deiconify()
        self._window.lift()

    def _do_update(self, text: str):
        mode = None
        body = text
        if isinstance(text, (tuple, list)):
            if len(text) > 1:
                mode, body = text[0], text[1]
            else:
                body = text[0]

        if mode and mode != self._mode:
            self._do_close()
            self._do_show(text)
            return

        if not self._window:
            self._do_show(text)
            return

        if hasattr(self, "_canvas") and self._canvas and self._font_obj:
            text_width = self._font_obj.measure(body)
            text_height = self._font_obj.metrics("linespace")
            pad_x = 18
            pad_y = 10
            
            x_btn_width = 30 if self._mode == "record" else 0
            done_icon_width = 30 if self._mode == "done" else 0
            
            width = text_width + pad_x * 2 + x_btn_width + done_icon_width
            height = text_height + pad_y * 2
            
            self._canvas.config(width=width, height=height)
            self._canvas.delete("all")
            r = 12
            color = "#222222"
            self._canvas.create_rectangle(r, 0, width - r, height, fill=color, outline=color)
            self._canvas.create_rectangle(0, r, width, height - r, fill=color, outline=color)
            self._canvas.create_oval(0, 0, 2 * r, 2 * r, fill=color, outline=color)
            self._canvas.create_oval(width - 2 * r, 0, width, 2 * r, fill=color, outline=color)
            self._canvas.create_oval(0, height - 2 * r, 2 * r, height, fill=color, outline=color)
            self._canvas.create_oval(width - 2 * r, height - 2 * r, width, height, fill=color, outline=color)
            
            if self._mode == "done":
                self._canvas.create_oval(pad_x, height//2 - 10, pad_x + 20, height//2 + 10, fill="#4CAF50", outline="#4CAF50")
                self._canvas.create_text(pad_x + 10, height // 2, text="✓", fill="white", font=(None, 12, "bold"))
                text_x = pad_x + done_icon_width + text_width // 2
            else:
                text_x = (width - x_btn_width) // 2
                
            self._text_id = self._canvas.create_text(text_x, height // 2, text=body, fill="#ffffff", font=self._font_obj)
            
            if self._mode == "record" and self.on_cancel:
                x_pos = width - 20
                x_id = self._canvas.create_text(x_pos, height // 2, text="✕", fill="#ff4444", font=(None, 12, "bold"))
                hit_area = self._canvas.create_rectangle(width - 40, 0, width, height, fill="#222222", outline="")
                self._canvas.tag_lower(hit_area, x_id)
                
                def _cancel_handler(e):
                    if self.on_cancel:
                        self.on_cancel()
                
                self._canvas.tag_bind(x_id, "<Button-1>", _cancel_handler)
                self._canvas.tag_bind(hit_area, "<Button-1>", _cancel_handler)
            
            self._window.update_idletasks()
            ws = self._window.winfo_screenwidth()
            hs = self._window.winfo_screenheight()
            x = (ws // 2) - (width // 2)
            y = hs - height - 60
            self._window.geometry(f"{width}x{height}+{x}+{y}")
            self._window.lift()

    def _do_close(self):
        if self._window:
            try:
                self._window.destroy()
            except Exception:
                pass
            self._window = None
            self._label = None

    def show(self, text: str):
        self._queue.put(("show", text))

    def update(self, text: str):
        self._queue.put(("update", text))

    def close(self):
        self._queue.put(("close", None))


def main():
    silent_start = "--silent" in sys.argv
    if not acquire_single_instance():
        log.info("Another WhisperGroq instance is already running, exiting")
        return
    log.info("Starting WhisperGroq (pid %d, silent=%s)", os.getpid(), silent_start)

    def print_banner(hotkey: str):
        banner = r"""
 __        ___     _                      ____                  
 \ \      / / |__ (_)___ _ __   ___ _ __ / ___|_ __ ___   __ _  
  \ \ /\ / /| '_ \| / __| '_ \ / _ \ '__| |  _| '__/ _ \ / _` | 
   \ V  V / | | | | \__ \ |_) |  __/ |  | |_| | | | (_) | (_| | 
    \_/\_/  |_| |_|_|___/ .__/ \___|_|   \____|_|  \___/ \__, | 
                        |_|                                 |_| 
"""
        print(banner)
        print(f"Developer: Rohan Sharvesh")
        print("License: MIT (see LICENSE file)")
        print("")
        print(f"Hold '{hotkey}' to record; release to send audio for transcription.")
        print("")

    print_banner(HOTKEY)
    # Use ctrl+alt as default if not in .env
    current_hotkey = os.getenv("HOTKEY", "ctrl+alt")
    print_banner(current_hotkey)
    def cancel_recording():
        with state_lock:
            if recording_state["is_recording"]:
                print("Recording cancelled (UI)")
                recording_state["is_recording"] = False
                try:
                    # stop the recorder but don't save anything
                    recorder._running.clear()
                    if recorder._rec_thread:
                        recorder._rec_thread.join()
                    gui.close()
                except Exception as ex:
                    print("Error cancelling:", ex)

    recorder = Recorder()
    gui = GUIManager(on_cancel=cancel_recording)

    recording_state = {"is_recording": False, "last_toggle_time": 0}
    state_lock = threading.Lock()

    def toggle_recording(e=None):
        with state_lock:
            now = time.time()
            # Debounce: ignore presses within 500ms
            if now - recording_state["last_toggle_time"] < 0.5:
                return
            recording_state["last_toggle_time"] = now
            watchdog.hotkey_fired_count += 1
            log.info("Hotkey fired (%s), recording=%s", current_hotkey, recording_state["is_recording"])

            if not recording_state["is_recording"]:
                # START RECORDING
                print("Start recording (toggle)")
                try:
                    gui.show(("record", f"Recording... [Press {current_hotkey} to stop]"))
                except Exception:
                    pass
                recorder.last_error = None
                recorder.start()
                started = recorder._started_event.wait(timeout=1.0)
                if not started:
                    msg = recorder.last_error or "Timeout opening audio input device"
                    log.error("Recording failed to start: %s", msg)
                    gui.update(f"Recording error: {msg}")
                    time.sleep(1.5)
                    gui.close()
                    return
                recording_state["is_recording"] = True
            else:
                # STOP RECORDING
                print("Stop recording (toggle)")
                recording_state["is_recording"] = False
                try:
                    fd, path = tempfile.mkstemp(suffix=".wav")
                    os.close(fd)
                    gui.update("Stopping... saving audio")
                    audio_path = recorder.stop(path)
                except Exception as ex:
                    log.error("Recording error: %s", ex)
                    print("Recording error:", ex, file=sys.stderr)
                    gui.update(f"Recording error: {ex}")
                    time.sleep(2)
                    gui.close()
                    return

                def _process():
                    try:
                        gui.update(("processing", "Processing audio..."))
                        text = transcribe_with_groq(audio_path)
                        if not text:
                            text = "(no transcription returned)"
                        print("Transcription:\n", text)
                        log.info("Transcribed %d characters", len(text))

                        try:
                            import pyperclip
                            pyperclip.copy(text)
                        except Exception:
                            try:
                                def _cb():
                                    try:
                                        gui.root.clipboard_clear()
                                        gui.root.clipboard_append(text)
                                        gui.root.update()
                                    except Exception:
                                        pass
                                gui.root.after(0, _cb)
                            except Exception:
                                pass

                        try:
                            # snippet = text if len(text) <= 300 else text[:300] + "..."
                            gui.show(("done", "Success! Copied to clipboard."))
                        except Exception:
                            pass

                        time.sleep(0.2)
                        try:
                            watchdog.ignore_own_input()
                            keyboard.press_and_release('ctrl+v')
                        except Exception:
                            pass

                        time.sleep(1.2)
                        try:
                            gui.close()
                        except Exception:
                            pass

                    except Exception as ex:
                        gui.update(f"Transcription error: {ex}")
                        log.error("Transcription error: %s", ex)
                        print("Transcription error:", ex, file=sys.stderr)
                    finally:
                        try:
                            os.remove(audio_path)
                        except Exception:
                            pass

                t = threading.Thread(target=_process, daemon=True)
                t.start()

    watchdog = HotkeyWatchdog(on_hook_dead=restart_self,
                              can_restart=lambda: not recording_state["is_recording"])

    # Register toggle handler
    try:
        keyboard.add_hotkey(current_hotkey, toggle_recording)
        log.info("Hotkey registered: %s", current_hotkey)
    except Exception as ex:
        log.exception("Error registering hotkey")
        print(f"Error registering hotkey: {ex}")

    watchdog.start()

    def create_image():
        # Create a simple icon: a circle with a letter 'W'
        width = 64
        height = 64
        color1 = "#222222"
        color2 = "#ffffff"
        image = Image.new('RGB', (width, height), color1)
        dc = ImageDraw.Draw(image)
        dc.ellipse((8, 8, 56, 56), fill="#50C878") # emerald green
        return image

    def on_quit(icon, item):
        log.info("Quit from tray menu")
        icon.stop()
        gui.root.after(0, gui.root.quit)
        os._exit(0)

    # Setup tray icon
    menu = (item('WhisperGroq (Active)', lambda: None, enabled=False), 
            item('Quit', on_quit))
    icon = pystray.Icon("WhisperGroq", create_image(), "WhisperGroq", menu)
    
    # Run icon in a separate thread
    threading.Thread(target=icon.run, daemon=True).start()

    print(f"Ready. Press '{current_hotkey}' to start/stop recording.")
    try:
        # Show a quick startup notification
        if not silent_start:
            gui.root.after(500, lambda: gui.show(("info", "WhisperGroq is running in background")))
            gui.root.after(3000, gui.close)
        
        gui.root.mainloop()
    except KeyboardInterrupt:
        print("Exiting")
        try:
            gui.root.quit()
        except Exception:
            pass


if __name__ == "__main__":
    main()
