"""
Qwen4 Phone Engine - Dark-Mode Windows UI Launcher (zero-dependency tkinter)
Controls the Snapdragon 8 Elite Hexagon v79 cDSP server on Galaxy S25 Ultra
over USB or Wireless ADB.
"""

import json
import os
import subprocess
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
import urllib.request

DEVICE_DIR = "/data/local/tmp/qwen4_engine"
HEALTH_URL = "http://127.0.0.1:8080/health"
DEFAULT_WIRELESS = os.environ.get("QWEN4_ADB_ADDR", "192.168.1.100:5555")
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def run_adb(args, timeout=15):
    cmd = ["adb"] + list(args)
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )
        return res.returncode, (res.stdout or "").strip(), (res.stderr or "").strip()
    except FileNotFoundError:
        return 127, "", "adb.exe not found in PATH"
    except subprocess.TimeoutExpired:
        return 124, "", f"adb timed out ({timeout}s)"
    except Exception as exc:
        return 1, "", str(exc)


class Qwen4LauncherApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Qwen4 Phone Engine — S25 Ultra NPU")
        self.root.geometry("540x470")
        self.root.minsize(500, 440)
        self.root.configure(bg="#12141a")
        self._busy = False
        self._stop_polling = False

        # Palette
        self.bg = "#12141a"
        self.card = "#1b1f2a"
        self.border = "#2d3343"
        self.fg = "#e6edf3"
        self.muted = "#8b949e"
        self.green = "#238636"
        self.green_hl = "#2ea043"
        self.red = "#da3633"
        self.red_hl = "#f85149"
        self.blue = "#1f6feb"
        self.blue_hl = "#388bfd"
        self.amber = "#d29922"

        self._build_ui()
        self._log("Ready. Polling ADB and http://127.0.0.1:8080/health every 2s.")
        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        pad = {"padx": 16, "pady": 8}

        # Header
        hdr = tk.Frame(self.root, bg=self.bg)
        hdr.pack(fill="x", padx=16, pady=(14, 6))
        tk.Label(
            hdr,
            text="Qwen4-35B-A3B Phone Engine",
            bg=self.bg,
            fg=self.fg,
            font=("Segoe UI", 15, "bold"),
        ).pack(side="left")
        tk.Label(
            hdr,
            text="Hexagon v79 cDSP",
            bg=self.bg,
            fg=self.muted,
            font=("Segoe UI", 10),
        ).pack(side="right", pady=(4, 0))

        # Status Card
        card = tk.Frame(self.root, bg=self.card, highlightbackground=self.border, highlightthickness=1)
        card.pack(fill="x", **pad)

        grid = tk.Frame(card, bg=self.card)
        grid.pack(fill="x", padx=14, pady=12)
        grid.columnconfigure(1, weight=1)

        self.var_adb = tk.StringVar(value="Checking...")
        self.var_state = tk.StringVar(value="STOPPED")
        self.var_rss = tk.StringVar(value="—")
        self.var_vtcm = tk.StringVar(value="—")

        rows = [
            ("ADB Device:", self.var_adb, "lbl_adb"),
            ("Engine Status:", self.var_state, "lbl_state"),
            ("Host VmRSS:", self.var_rss, "lbl_rss"),
            ("cDSP VTCM / HVX:", self.var_vtcm, "lbl_vtcm"),
        ]
        for r, (label, var, attr) in enumerate(rows):
            tk.Label(
                grid, text=label, bg=self.card, fg=self.muted, font=("Segoe UI", 10), anchor="w"
            ).grid(row=r, column=0, sticky="w", pady=3, padx=(0, 12))
            lbl = tk.Label(
                grid, textvariable=var, bg=self.card, fg=self.fg, font=("Segoe UI", 10, "bold"), anchor="w"
            )
            lbl.grid(row=r, column=1, sticky="w", pady=3)
            setattr(self, attr, lbl)

        # Primary Controls
        btn_row = tk.Frame(self.root, bg=self.bg)
        btn_row.pack(fill="x", padx=16, pady=(6, 8))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)

        self.btn_start = tk.Button(
            btn_row,
            text="Start AI on Phone",
            command=self._on_start,
            bg=self.green,
            fg="#ffffff",
            activebackground=self.green_hl,
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 11, "bold"),
            pady=10,
            cursor="hand2",
        )
        self.btn_start.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_stop = tk.Button(
            btn_row,
            text="Stop AI & Free RAM",
            command=self._on_stop,
            bg=self.red,
            fg="#ffffff",
            activebackground=self.red_hl,
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 11, "bold"),
            pady=10,
            cursor="hand2",
        )
        self.btn_stop.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # Wireless ADB Card
        wcard = tk.Frame(self.root, bg=self.card, highlightbackground=self.border, highlightthickness=1)
        wcard.pack(fill="x", **pad)

        tk.Label(
            wcard,
            text="Wireless ADB (run phone on wall charger without USB)",
            bg=self.card,
            fg=self.muted,
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=14, pady=(10, 4))

        wrow = tk.Frame(wcard, bg=self.card)
        wrow.pack(fill="x", padx=14, pady=(0, 12))

        self.var_ip = tk.StringVar(value=DEFAULT_WIRELESS)
        entry = tk.Entry(
            wrow,
            textvariable=self.var_ip,
            bg="#0d1117",
            fg=self.fg,
            insertbackground=self.fg,
            relief="flat",
            highlightbackground=self.border,
            highlightthickness=1,
            font=("Consolas", 10),
        )
        entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))

        self.btn_connect = tk.Button(
            wrow,
            text="Connect",
            command=self._on_connect,
            bg=self.blue,
            fg="#ffffff",
            activebackground=self.blue_hl,
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=5,
            cursor="hand2",
        )
        self.btn_connect.pack(side="right")

        # Activity Log
        log_frame = tk.Frame(self.root, bg=self.card, highlightbackground=self.border, highlightthickness=1)
        log_frame.pack(fill="both", expand=True, padx=16, pady=(6, 14))

        self.txt_log = tk.Text(
            log_frame,
            bg="#0d1117",
            fg="#c9d1d9",
            font=("Consolas", 9),
            relief="flat",
            height=7,
            state="disabled",
            wrap="word",
        )
        self.txt_log.pack(fill="both", expand=True, padx=6, pady=6)

    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"

        def append():
            self.txt_log.configure(state="normal")
            self.txt_log.insert("end", line)
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")

        self.root.after(0, append)

    def _set_buttons_enabled(self, enabled: bool):
        st = "normal" if enabled else "disabled"

        def apply():
            self.btn_start.configure(state=st)
            self.btn_stop.configure(state=st)
            self.btn_connect.configure(state=st)

        self.root.after(0, apply)

    def _poll_loop(self):
        while not self._stop_polling:
            adb_text = "Not Connected"
            adb_color = self.red
            rc, out, err = run_adb(["devices"], timeout=4)
            if rc == 0:
                devs = []
                for ln in out.splitlines()[1:]:
                    parts = ln.split()
                    if len(parts) >= 2 and parts[1] == "device":
                        devs.append(parts[0])
                if devs:
                    adb_text = "Connected (" + ", ".join(devs) + ")"
                    adb_color = self.green_hl
                else:
                    adb_text = "No device attached"
            else:
                adb_text = err or "ADB error"

            state_text = "STOPPED"
            state_color = self.muted
            rss_text = "—"
            vtcm_text = "—"

            try:
                req = urllib.request.Request(HEALTH_URL, method="GET")
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        state_text = "RUNNING  (http://127.0.0.1:8080/v1)"
                        state_color = self.green_hl
                        rss_mb = data.get("vmrss_mb", 0.0)
                        vtcm_kb = data.get("vtcm_kb", 0)
                        hvx_t = data.get("hvx_threads", 0)
                        rss_text = f"{rss_mb:.2f} MB  (limit < 6800 MB)"
                        vtcm_text = f"{vtcm_kb} KB VTCM | {hvx_t} HVX threads"
            except Exception:
                # Check if qwen4_host is currently loading slabs
                if adb_color == self.green_hl:
                    prc, pout, _ = run_adb(["shell", "pidof qwen4_host"], timeout=3)
                    if prc == 0 and pout.strip():
                        state_text = f"LOADING WEIGHTS (PID {pout.strip()})..."
                        state_color = self.amber

            def update_ui():
                self.var_adb.set(adb_text)
                self.lbl_adb.configure(fg=adb_color)
                self.var_state.set(state_text)
                self.lbl_state.configure(fg=state_color)
                self.var_rss.set(rss_text)
                self.var_vtcm.set(vtcm_text)

            if not self._stop_polling:
                self.root.after(0, update_ui)
            time.sleep(2.0)

    def _run_async(self, fn):
        if self._busy:
            return
        self._busy = True
        self._set_buttons_enabled(False)

        def worker():
            try:
                fn()
            finally:
                self._busy = False
                self._set_buttons_enabled(True)

        threading.Thread(target=worker, daemon=True).start()

    def _on_start(self):
        def task():
            self._log("Forwarding tcp:8080 -> phone tcp:8080...")
            rc, out, err = run_adb(["forward", "tcp:8080", "tcp:8080"], timeout=10)
            if rc != 0:
                self._log(f"ERROR: adb forward failed: {err or out}")
                return

            self._log("Launching qwen4_host --model weights.q4bin --serve (detached via setsid)...")
            cmd = (
                "killall -9 qwen4_host 2>/dev/null || true; sleep 1; "
                f"setsid sh -c 'cd {DEVICE_DIR} && "
                f"LD_LIBRARY_PATH=/vendor/lib64:/system/vendor/lib64:{DEVICE_DIR} "
                f"DSP_LIBRARY_PATH=\"{DEVICE_DIR};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp\" "
                f"ADSP_LIBRARY_PATH=\"{DEVICE_DIR};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp\" "
                f"./qwen4_host --model {DEVICE_DIR}/weights.q4bin --serve --port 8080 --ctx 16384' "
                f"</dev/null >{DEVICE_DIR}/live_server.log 2>&1 &"
            )
            rc, out, err = run_adb(["shell", cmd], timeout=15)
            if rc != 0:
                self._log(f"ERROR: launch failed: {err or out}")
                return
            self._log("Server launched! Loading ~6.1 GB pinned rpcmem slabs (~10-20s)...")

        self._run_async(task)

    def _on_stop(self):
        def task():
            self._log("Stopping qwen4_host on phone to free pinned RAM...")
            run_adb(["shell", "killall qwen4_host 2>/dev/null || true"], timeout=8)
            time.sleep(0.8)
            rc, pid_out, _ = run_adb(["shell", "pidof qwen4_host"], timeout=5)
            if pid_out.strip():
                run_adb(["shell", "killall -9 qwen4_host 2>/dev/null || true"], timeout=8)
                time.sleep(0.5)
                _, pid_out, _ = run_adb(["shell", "pidof qwen4_host"], timeout=5)

            run_adb(["forward", "--remove", "tcp:8080"], timeout=5)
            if not pid_out.strip():
                self._log("STOPPED: pidof qwen4_host is empty. Pinned RAM freed; weights.q4bin preserved on storage.")
            else:
                self._log(f"WARN: qwen4_host still running (PID {pid_out.strip()})")

        self._run_async(task)

    def _on_connect(self):
        addr = self.var_ip.get().strip()
        if not addr:
            self._log("Enter IP:Port (e.g. 192.168.1.100:5555) first.")
            return

        def task():
            self._log(f"Connecting wireless ADB to {addr}...")
            rc, out, err = run_adb(["connect", addr], timeout=12)
            msg = out or err or f"exit {rc}"
            self._log(f"adb connect: {msg}")

        self._run_async(task)

    def _on_close(self):
        self._stop_polling = True
        self.root.destroy()


def main():
    root = tk.Tk()
    Qwen4LauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
