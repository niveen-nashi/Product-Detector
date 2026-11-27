"""
Product Detector - Phases 1 and 2 in a single file

PHASE = 1 : webcam object detection + labels (all COCO objects)
PHASE = 2 : objects only (no people) + exact-model guess + price search

Controls (Phase 2):
  S = quick price search using the generic label (e.g. "cell phone")
  L = identify the exact product with Google Lens, then search prices for it
  M = type the exact model yourself (Enter = search, Esc = cancel)
Controls (both phases):
  Q = quit

Phase 2 reads the API key from localsettings.env (same folder as this script):
  SERPER_API_KEY=your_key_here
"""

import os
import sys
import subprocess
import threading
import webbrowser
from pathlib import Path
from urllib.parse import quote_plus

# ====================== CHOOSE THE PHASE ======================
PHASE = 2   # 1 = detection only, 2 = detection + price search
# ===============================================================


def ensure(package, import_name=None):
    try:
        __import__(import_name or package)
    except ImportError:
        print(f"Installing {package} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])


ensure("opencv-python", "cv2")
ensure("ultralytics")
ensure("requests")
ensure("python-dotenv", "dotenv")

import cv2
import requests
from dotenv import load_dotenv
from ultralytics import YOLO

# ---------------- Load API key (used in Phase 2) ----------------
load_dotenv(Path(__file__).parent / "localsettings.env")
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()

# ---------------- Settings ----------------
COUNTRY = "us"             # Google country code (try "ae" if results are poor)
CAMERA_INDEX = 0           # 0 = default webcam, try 1 if it doesn't open
CONF_THRESHOLD = 0.5 if PHASE == 1 else 0.6
MODEL_NAME = "yolov8n.pt"  # downloads automatically on first run
MAX_RESULTS = 5
BOX_PADDING = 0.10         # extra margin around the object when cropping for Lens

RENAME = {"cell phone": "phone", "tv": "monitor/TV", "remote": "remote control"}

state = {
    "status": "S = quick search | L = identify model | M = type model | Q = quit"
    if SERPER_API_KEY else "No API key found (S/M open Google Shopping in browser)",
    "guess": "",
    "results": [],
    "busy": False,
    "typing": False,
    "buffer": "",
}


class StepError(Exception):
    """An error that already has a readable message for the screen."""


# ======================= PHASE 2: SEARCH =======================
def ascii_only(text):
    return text.encode("ascii", "ignore").decode()


def serper_post(endpoint, payload):
    resp = requests.post(
        f"https://google.serper.dev/{endpoint}",
        headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
        json=payload,
        timeout=40,
    )
    if resp.status_code != 200:
        print(f"[serper/{endpoint}] HTTP {resp.status_code}: {resp.text[:300]}")
        raise StepError(f"{endpoint} failed (HTTP {resp.status_code}) - see terminal")
    return resp.json()


def shopping_search(query):
    """Search Google Shopping for prices and store the top results."""
    state["results"] = []

    if not SERPER_API_KEY:
        webbrowser.open(f"https://www.google.com/search?tbm=shop&q={quote_plus(query)}")
        state["status"] = "No API key: opened Google Shopping in browser"
        return

    state["status"] = f"Searching prices for '{query}' ..."
    items = serper_post("shopping", {"q": query, "gl": COUNTRY}).get("shopping", [])[:MAX_RESULTS]

    if not items:
        state["status"] = f"No price results for '{query}'"
        return

    state["results"] = [
        {
            "title": ascii_only(it.get("title", "?")),
            "price": ascii_only(str(it.get("price", "N/A"))),
            "source": ascii_only(it.get("source", "?")),
            "link": it.get("link", ""),
        }
        for it in items
    ]
    state["status"] = f"Prices for '{query}'"

    print(f"\n=== {query} ===")
    for i, r in enumerate(state["results"], 1):
        print(f"{i}. {r['price']:>12} | {r['source']} | {r['title'][:60]}")
        print(f"   {r['link']}")


def upload_litterbox(jpg_bytes):
    resp = requests.post(
        "https://litterbox.catbox.moe/resources/internals/api.php",
        data={"reqtype": "fileupload", "time": "1h"},
        files={"fileToUpload": ("capture.jpg", jpg_bytes, "image/jpeg")},
        timeout=60,
    )
    resp.raise_for_status()
    url = resp.text.strip()
    if not url.startswith("http"):
        raise RuntimeError(f"bad reply: {url[:100]}")
    return url


def upload_tmpfiles(jpg_bytes):
    resp = requests.post(
        "https://tmpfiles.org/api/v1/upload",
        files={"file": ("capture.jpg", jpg_bytes, "image/jpeg")},
        timeout=60,
    )
    resp.raise_for_status()
    url = resp.json()["data"]["url"]
    url = url.replace("http://", "https://", 1)
    return url.replace("tmpfiles.org/", "tmpfiles.org/dl/", 1)  # direct-download link


def upload_temp_image(jpg_bytes):
    """Try each free temporary host until one works."""
    for name, fn in (("litterbox", upload_litterbox), ("tmpfiles", upload_tmpfiles)):
        try:
            url = fn(jpg_bytes)
            print(f"[upload] {name}: {url}")
            return url
        except Exception as e:
            print(f"[upload] {name} failed: {type(e).__name__}: {e}")
    raise StepError("Image upload failed on all hosts - see terminal")


def clean_guess(title):
    """Shorten a long page title into a product-like search phrase."""
    for sep in (" - ", " | ", " : ", " \u2013 "):
        title = title.split(sep)[0]
    return " ".join(ascii_only(title).split()[:8])


def collect_titles(node, out):
    """Walk the whole Lens response and collect every 'title' text, in order."""
    if isinstance(node, dict):
        t = node.get("title")
        if isinstance(t, str) and t.strip():
            out.append(t.strip())
        for v in node.values():
            collect_titles(v, out)
    elif isinstance(node, list):
        for v in node:
            collect_titles(v, out)


def identify_with_lens(crop):
    """Crop -> upload -> Google Lens -> best guess -> price search."""
    if not SERPER_API_KEY:
        state["status"] = "Lens needs an API key (see localsettings.env)"
        return

    state["results"] = []
    state["guess"] = ""

    state["status"] = "Step 1/3: uploading image ..."
    ok, buf = cv2.imencode(".jpg", crop)
    if not ok:
        raise StepError("Could not encode the image")
    image_url = upload_temp_image(buf.tobytes())

    state["status"] = "Step 2/3: asking Google Lens ..."
    data = serper_post("lens", {"url": image_url})
    print("[lens] response keys:", list(data.keys()))

    titles = []
    collect_titles(data, titles)
    titles = list(dict.fromkeys(titles))  # remove duplicates, keep order

    if not titles:
        print("[lens] raw response:", str(data)[:500])
        state["status"] = "Lens found nothing. Press M and type the model"
        return

    print("Lens matches:")
    for t in titles[:5]:
        print("  -", ascii_only(t)[:80])

    state["guess"] = clean_guess(titles[0])

    state["status"] = "Step 3/3: searching prices ..."
    shopping_search(state["guess"])


def run_in_thread(func, *args):
    """Run a search in the background so the camera doesn't freeze."""
    if state["busy"]:
        return
    state["busy"] = True

    def worker():
        try:
            func(*args)
        except StepError as e:
            state["status"] = str(e)
        except Exception as e:
            print(f"[error] {type(e).__name__}: {e}")
            state["status"] = f"Failed: {type(e).__name__} - see terminal"
        finally:
            state["busy"] = False

    threading.Thread(target=worker, daemon=True).start()


# ======================= DRAWING =======================
def draw_label(frame, text, x, y, color):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    top = max(y - th - base - 4, 0)
    cv2.rectangle(frame, (x, top), (x + tw + 6, top + th + base + 4), color, -1)
    cv2.putText(frame, text, (x + 3, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def draw_panel(frame):
    lines = [state["status"]]
    if state["guess"]:
        lines.append(f"Guess: {state['guess']}")
    lines += [
        f"{i}. {r['price']} - {r['source']}: {r['title'][:35]}"
        for i, r in enumerate(state["results"], 1)
    ]
    if state["typing"]:
        lines.append(f"Model> {state['buffer']}_")

    h = 24 * len(lines) + 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (8, 22 + 24 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def crop_object(raw, box):
    h, w = raw.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = int((x2 - x1) * BOX_PADDING), int((y2 - y1) * BOX_PADDING)
    x1, y1 = max(x1 - pw, 0), max(y1 - ph, 0)
    x2, y2 = min(x2 + pw, w), min(y2 + ph, h)
    return raw[y1:y2, x1:x2].copy()


# ======================= MAIN =======================
def main():
    model = YOLO(MODEL_NAME)

    # Phase 1: detect everything. Phase 2: ignore "person".
    if PHASE == 1:
        object_ids = None
    else:
        object_ids = [i for i, n in model.names.items() if n != "person"]

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    print(f"Running PHASE {PHASE}.")
    if PHASE == 2:
        print("API key loaded:", bool(SERPER_API_KEY))
        print("S = quick search, L = Lens identify, M = type model, Q = quit.")
    else:
        print("Press Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Error: failed to read frame.")
            break

        raw = frame.copy()  # clean copy (no drawings) for cropping
        results = model(frame, conf=CONF_THRESHOLD, classes=object_ids, verbose=False)[0]

        best = None  # (confidence, raw_name, box)
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            raw_name = model.names[int(box.cls[0])]
            name = RENAME.get(raw_name, raw_name)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            draw_label(frame, f"{name} {conf:.0%}", x1, y1, (0, 255, 0))

            if best is None or conf > best[0]:
                best = (conf, raw_name, (x1, y1, x2, y2))

        if PHASE == 2:
            draw_panel(frame)

        cv2.imshow(f"Product Detector - Phase {PHASE} (Q = quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            continue

        # Phase 1 only needs Q
        if PHASE == 1:
            if key == ord("q"):
                break
            continue

        # ----- Phase 2: typing mode (manual model entry) -----
        if state["typing"]:
            if key == 13:  # Enter
                query = state["buffer"].strip()
                state["typing"] = False
                state["buffer"] = ""
                if query:
                    state["guess"] = query
                    run_in_thread(shopping_search, query)
            elif key == 27:  # Esc
                state["typing"] = False
                state["buffer"] = ""
            elif key == 8:  # Backspace
                state["buffer"] = state["buffer"][:-1]
            elif 32 <= key <= 126:
                state["buffer"] += chr(key)
            continue

        # ----- Phase 2: normal mode -----
        if key == ord("q"):
            break
        elif key == ord("m"):
            state["typing"] = True
            state["buffer"] = ""
        elif key == ord("s"):
            if best is None:
                state["status"] = "No object detected - show an object first"
            else:
                state["guess"] = ""
                run_in_thread(shopping_search, best[1])
        elif key == ord("l"):
            if best is None:
                state["status"] = "No object detected - show an object first"
            else:
                run_in_thread(identify_with_lens, crop_object(raw, best[2]))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()