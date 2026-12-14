"""
Gyva demonstracija su internetine kamera.

Kamera -> veido orientyrai (MediaPipe; jei nera - OpenCV) -> pozymiai -> hibridinis modelis
-> asmeninis profilis -> PASIULYMAS. Veidrodeliai (ekrane) pasisuka TIK vairuotojui patvirtinus
(ENTER) ir tik kai "automobilis stovi" - taip laikomasi taisykles, kad AI nevaldo irenginio
be zmogaus patvirtinimo.

Klavisai:
  C        - kalibruoti (atsisedus iprastai ~60 cm nuo kameros, ziurint tiesiai)
  1 / 2 / 3 - pasirinkti vairuotojo profili (kaip atminties mygtukai)
  ENTER    - patvirtinti pasiulyma (veidrodeliai pradeda suktis)
  W/S A/D  - rankinis kairiojo veidrodelio pataisymas (vert. / horiz.)
  I/K J/L  - rankinis desiniojo veidrodelio pataisymas
  P        - issaugoti rankini pataisyma i profili
  V        - imituoti "automobilis vaziuoja / stovi"
  Q / ESC  - iseiti

Paleidimas (is projekto aplanko):  python src/demo_camera.py
"""
import json
import math
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES, GEO_PHYS, build_features, eye_physics  # noqa: E402
from geometry import IMG_W, mirror_angles, project  # noqa: E402
from models import DriverProfile  # noqa: E402

if getattr(sys, "frozen", False):      # paleista kaip .exe programa
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent.parent
CAMERA_INDEX = 0
WEBCAM_FOV_DEG = 60          # tipines nesiojamo kompiuterio kameros horizontalus matymo laukas
YAW_SIGN, PITCH_SIGN = 1, 1  # jei pasukus galva i kaire "yaw" rodomas neigiamas - pakeiskite i -1
TOL, MOTOR_SPEED, WINDOW = 0.5, 3.0, 10
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
PROFILES_FILE = ROOT / "profiles.json"


# ---------------- Veido orientyru detektoriai ----------------
class MediaPipeDetector:
    name = "MediaPipe Face Landmarker"

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        path = ROOT / "models" / "face_landmarker.task"
        if not path.exists():
            print("Atsisiunciamas MediaPipe modelis (~4 MB)...")
            path.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, path)
        opts = vision.FaceLandmarkerOptions(
            # modelis perduodamas baitais, ne keliu: MediaPipe neatidaro kelių su lietuviškomis raidėmis (pvz., „inžinerijos“)
            base_options=mp_python.BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_facial_transformation_matrixes=True)
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self.mp = mp
        self.t0 = time.time()

    def detect(self, frame):
        h, w = frame.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = self.lm.detect_for_video(img, int((time.time() - self.t0) * 1000))
        if not res.face_landmarks:
            return None
        L = res.face_landmarks[0]
        P = lambda i: np.array([L[i].x * w, L[i].y * h])  # noqa: E731
        R = np.array(res.facial_transformation_matrixes[0])[:3, :3]
        pose = (YAW_SIGN * math.degrees(math.atan2(R[0, 2], R[2, 2])),
                PITCH_SIGN * math.degrees(math.atan2(-R[1, 2], R[2, 2])),
                math.degrees(math.atan2(R[1, 0], R[0, 0])))
        return {"eyes": (P(468), P(473)), "cheeks": (P(234), P(454)), "forehead": P(10), "chin": P(152),
                "pose": pose}


class HaarDetector:
    """Atsarginis variantas be MediaPipe: tik akys ir veido staciakampis, galvos pasukimas = 0."""
    name = "OpenCV Haar (atsarginis)"

    def __init__(self):
        import os
        dirs = [getattr(getattr(cv2, "data", None), "haarcascades", ""), "/usr/share/opencv4/haarcascades/",
                "/usr/share/opencv/haarcascades/"]
        d = next((d for d in dirs if d and os.path.exists(d + "haarcascade_frontalface_default.xml")), None)
        if d is None:
            raise RuntimeError("nerasti OpenCV veido aptikimo failai")
        self.face = self._load(d + "haarcascade_frontalface_default.xml")
        self.eye = self._load(d + "haarcascade_eye_tree_eyeglasses.xml")

    @staticmethod
    def _load(fn):
        """Įkeliama per atmintį – veikia ir kai kelyje yra lietuviškų raidžių."""
        fs = cv2.FileStorage(open(fn, encoding="utf-8").read(), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        c = cv2.CascadeClassifier()
        c.read(fs.getFirstTopLevelNode())
        return c

    def detect(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face.detectMultiScale(g, 1.15, 6, minSize=(90, 90))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        eyes = sorted(self.eye.detectMultiScale(g[y:y + h * 5 // 8, x:x + w], 1.1, 6), key=lambda e: -e[2])[:2]
        if len(eyes) == 2:
            c = sorted([np.array([x + ex + ew / 2, y + ey + eh / 2]) for ex, ey, ew, eh in eyes], key=lambda p: p[0])
        else:
            c = [np.array([x + 0.3 * w, y + 0.4 * h]), np.array([x + 0.7 * w, y + 0.4 * h])]
        return {"eyes": (c[0], c[1]), "cheeks": (np.array([x, y + 0.5 * h]), np.array([x + w, y + 0.5 * h])),
                "forehead": np.array([x + w / 2, y + 0.1 * h]), "chin": np.array([x + w / 2, y + h]),
                "pose": (0.0, 0.0, 0.0)}


def make_detector():
    try:
        return MediaPipeDetector()
    except Exception as e:  # noqa: BLE001
        print(f"MediaPipe nepasiekiamas ({e}). Naudojamas OpenCV.")
        return HaarDetector()


# ---------------- Pozymiai ----------------
def raw_features(det, f_px, w, h):
    (l, r), (c1, c2) = det["eyes"], det["cheeks"]
    mid = (l + r) / 2
    yaw, pitch, roll = det["pose"]
    return {"u_n": (mid[0] - w / 2) / f_px, "v_n": (mid[1] - h / 2) / f_px,
            "ipd_n": np.linalg.norm(l - r) / f_px, "face_w_n": np.linalg.norm(c1 - c2) / f_px,
            "face_h_n": np.linalg.norm(det["forehead"] - det["chin"]) / f_px,
            "yaw_est": yaw, "pitch_est": pitch, "roll_est": roll}


def nominal_features():
    """Kokius pozymius automobilio kamera matytu vidutiniam vairuotojui (kalibravimo tikslas)."""
    pts = np.array([[0, 0.0315, 0], [0, -0.0315, 0], [-0.03, 0.0677, -0.04], [-0.03, -0.0677, -0.04],
                    [0.01, 0, 0.07], [0.02, 0, -0.12]])
    px = project(pts)
    from geometry import CX, CY, FOCAL_PX
    mid = (px[0] + px[1]) / 2
    return {"u_n": (mid[0] - CX) / FOCAL_PX, "v_n": (mid[1] - CY) / FOCAL_PX,
            "ipd_n": np.linalg.norm(px[0] - px[1]) / FOCAL_PX, "face_w_n": np.linalg.norm(px[2] - px[3]) / FOCAL_PX,
            "face_h_n": np.linalg.norm(px[4] - px[5]) / FOCAL_PX}


class Calibration:
    """Perkelia internetines kameros pozymius i automobilio kameros 'erdve'."""
    def __init__(self):
        self.ref = None
        self.nom = nominal_features()

    def set(self, f):
        self.ref = dict(f)

    def apply(self, f):
        g = dict(f)
        s = self.nom["ipd_n"] / self.ref["ipd_n"]          # kameru atstumo / zidinio santykis
        g["u_n"] = self.nom["u_n"] + (f["u_n"] - self.ref["u_n"]) * s
        g["v_n"] = self.nom["v_n"] + (f["v_n"] - self.ref["v_n"]) * s
        for k in ("ipd_n", "face_w_n", "face_h_n"):
            g[k] = f[k] * self.nom[k] / self.ref[k]
        return g


# ---------------- Veidrodeliai ir profiliai ----------------
class Mirrors:
    def __init__(self):
        self.angle = mirror_angles(np.zeros(3))[0].copy()
        self.target = self.angle.copy()
        self.moving = False

    def step(self, dt):
        if not self.moving:
            return
        err = self.target - self.angle
        if np.all(np.abs(err) < 0.05):
            self.moving = False
            return
        self.angle += np.clip(2.0 * err, -1, 1) * MOTOR_SPEED * dt


def load_profiles():
    try:
        data = json.load(open(PROFILES_FILE))
    except Exception:  # noqa: BLE001
        data = {}
    profs = {}
    for k in ("1", "2", "3"):
        p = DriverProfile()
        if k in data:
            p.sum, p.n = np.array(data[k]["sum"]), data[k]["n"]
        profs[k] = p
    return profs


def save_profiles(profs):
    json.dump({k: {"sum": p.sum.tolist(), "n": p.n} for k, p in profs.items()}, open(PROFILES_FILE, "w"), indent=1)


# ---------------- Piesimas ----------------
def put(img, text, y, color=(255, 255, 255), scale=0.5, x=10):
    """Tekstas ant tamsaus fono (aiskiai matosi bet kokiame vaizde)."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    roi = img[max(0, y - h - 4):y + base + 2, max(0, x - 4):x + w + 4]
    if roi.size:
        roi[:] = (roi * 0.35).astype(roi.dtype)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# Automobilio vaizdas is virsaus: skydelio mastelis ir padetis
PANEL_W, PANEL_H, SCALE = 384, 288, 48          # px, px, px/m
PANEL_TOP = 38                                  # px nuo skydelio viršaus iki automobilio priekio
ZOOM = 5                                        # kampu pokyciai ekrane padidinami 5 kartus, kad matytusi
CAR_CENTER_Y = -0.40                            # automobilio asis y koordinate (m), akys - 0
CAR_FRONT, CAR_REAR, CAR_HALF_W = 2.0, -2.5, 0.85


def _to_px(x, y, ox, oy):
    """Automobilio koordinates (x - i prieki, y - i kaire) -> skydelio pikseliai (prieki - virsus)."""
    return int(ox - (y - CAR_CENTER_Y) * SCALE), int(oy - x * SCALE)


NOMINAL = mirror_angles(np.zeros(3))[0]


def _mirror_geometry(key, angles):
    """Veidrodelio stiklo kryptis ir kryptis, kuria vairuotojas mato veidrodelyje (is virsaus)."""
    from geometry import MIRRORS
    i = 0 if key == "L" else 2
    base = NOMINAL[i]
    yaw = math.radians(base + ZOOM * (angles[i] - base))
    n = np.array([-math.cos(yaw), math.sin(yaw)])           # normale (x, y)
    m = MIRRORS[key]["pos"][:2]
    d = m / np.linalg.norm(m)                               # spindulys nuo akiu iki veidrodelio
    r = d - 2 * np.dot(d, n) * n                            # atspindetas spindulys
    g = np.array([n[1], -n[0]])                             # stiklo kryptis (statmena normalei)
    return m, g, r


def _poly(pts, ox, oy):
    return np.array([_to_px(x, y, ox, oy) for x, y in pts], np.int32)


def _rounded_outline(front, rear, half_w, cy, r_front=0.55, r_rear=0.35, n=8):
    """Kebulo kontūras iš viršaus: stačiakampis su suapvalintais kampais (x - į priekį, y - į kairę)."""
    pts = []
    for (cx_, cyy, r, a0, a1) in ((front - r_front, cy + half_w - r_front, r_front, 0, 90),
                                  (rear + r_rear, cy + half_w - r_rear, r_rear, 90, 180),
                                  (rear + r_rear, cy - half_w + r_rear, r_rear, 180, 270),
                                  (front - r_front, cy - half_w + r_front, r_front, 270, 360)):
        for k in range(n + 1):
            a = math.radians(a0 + (a1 - a0) * k / n)
            pts.append((cx_ + r * math.cos(a), cyy + r * math.sin(a)))
    return pts


def draw_car(img, ox, oy):
    """Paprastas sedano siluetas iš viršaus (kebulas, stiklai, stogas, žibintai, ratai)."""
    cy, hw = CAR_CENTER_Y, CAR_HALF_W
    # ratai (šiek tiek išsikiša už kebulo)
    for wx in (1.3, -1.55):
        for side in (1, -1):
            c = _to_px(wx, cy + side * (hw - 0.02), ox, oy)
            cv2.rectangle(img, (c[0] - 5, c[1] - 13), (c[0] + 5, c[1] + 13), (25, 25, 25), -1)
    # kebulas
    body = _poly(_rounded_outline(CAR_FRONT, CAR_REAR, hw, cy), ox, oy)
    cv2.fillPoly(img, [body], (95, 85, 75), cv2.LINE_AA)
    cv2.polylines(img, [body], True, (175, 170, 165), 1, cv2.LINE_AA)
    glass = (70, 55, 40)
    # priekinis stiklas, stogas, galinis stiklas
    ws = _poly([(1.05, cy + hw - 0.12), (1.05, cy - hw + 0.12), (0.45, cy - hw + 0.18), (0.45, cy + hw - 0.18)], ox, oy)
    roof = _poly([(0.45, cy + hw - 0.18), (0.45, cy - hw + 0.18), (-1.05, cy - hw + 0.2), (-1.05, cy + hw - 0.2)], ox, oy)
    rw = _poly([(-1.05, cy + hw - 0.2), (-1.05, cy - hw + 0.2), (-1.5, cy - hw + 0.14), (-1.5, cy + hw - 0.14)], ox, oy)
    cv2.fillPoly(img, [ws, rw], glass, cv2.LINE_AA)
    cv2.fillPoly(img, [roof], (110, 100, 90), cv2.LINE_AA)
    cv2.polylines(img, [ws, roof, rw], True, (150, 145, 140), 1, cv2.LINE_AA)
    # šoniniai langai (siauros juostelės)
    for side in (1, -1):
        y_in, y_out = cy + side * (hw - 0.18), cy + side * (hw - 0.07)
        win = _poly([(0.45, y_in), (0.45, y_out), (-1.05, y_out), (-1.05, y_in)], ox, oy)
        cv2.fillPoly(img, [win], glass, cv2.LINE_AA)
    # kapoto linijos
    for side in (1, -1):
        a = _to_px(1.85, cy + side * 0.35, ox, oy); b = _to_px(1.1, cy + side * 0.45, ox, oy)
        cv2.line(img, a, b, (130, 125, 120), 1, cv2.LINE_AA)
    # žibintai
    for side in (1, -1):
        hl = _poly([(1.95, cy + side * (hw - 0.12)), (1.9, cy + side * (hw - 0.45)), (1.78, cy + side * (hw - 0.4)), (1.8, cy + side * (hw - 0.08))], ox, oy)
        cv2.fillPoly(img, [hl], (210, 235, 245), cv2.LINE_AA)
        tl = _poly([(-2.45, cy + side * (hw - 0.1)), (-2.45, cy + side * (hw - 0.4)), (-2.35, cy + side * (hw - 0.4)), (-2.35, cy + side * (hw - 0.08))], ox, oy)
        cv2.fillPoly(img, [tl], (40, 40, 200), cv2.LINE_AA)


_SPRITE = None
THEME = "light"            # "light" – šviesus stiklo stilius, "dark" – tamsus
FADE = False               # šviesiame stiliuje: balta pereina į juodą


def car_sprite(K=4):
    """Automobilio ir veidrodėlių korpusų vaizdas iš viršaus, nupieštas didesne raiška ir sumažintas (glotnūs kraštai).
    Grąžina (BGR vaizdas, alfa kaukė) skydelio dydžio."""
    global _SPRITE
    if _SPRITE is not None:
        return _SPRITE
    LT = THEME == "light"
    Wd, Hd = PANEL_W * K, PANEL_H * K
    ox, oy = PANEL_W // 2, PANEL_TOP + int(CAR_FRONT * SCALE)
    P = lambda x, y: (int((ox - (y - CAR_CENTER_Y) * SCALE) * K), int((oy - x * SCALE) * K))
    poly = lambda pts: np.array([P(x, y) for x, y in pts], np.int32)
    img = np.zeros((Hd, Wd, 3), np.float32); al = np.zeros((Hd, Wd), np.float32)
    cy, hw = CAR_CENTER_Y, CAR_HALF_W

    def fill(pts, color, a=1.0, blur=0):
        m = np.zeros((Hd, Wd), np.float32)
        cv2.fillPoly(m, [pts], 1.0, cv2.LINE_AA)
        if blur: m = cv2.GaussianBlur(m, (0, 0), blur * K)
        m *= a
        img[:] = img * (1 - m[..., None]) + np.array(color, np.float32) * m[..., None]
        al[:] = np.maximum(al, m)

    def outline(front, rear, w_front, w_mid, w_rear, n=60):
        """Kebulo kontūras: plotis keičiasi išilgai (siauresnis priekis ir galas, suapvalinti kampai)."""
        L = front - rear; left, right = [], []
        for k in range(n + 1):
            t = k / n; x = rear + L * t
            if t > 0.78:   w = w_mid + (w_front - w_mid) * ((t - 0.78) / 0.22) ** 2
            elif t < 0.18: w = w_mid + (w_rear - w_mid) * ((0.18 - t) / 0.18) ** 2
            else:          w = w_mid
            # suapvalinti priekį ir galą
            if t > 0.965: w *= math.sqrt(max(0, 1 - ((t - 0.965) / 0.035) ** 2))
            if t < 0.03:  w *= math.sqrt(max(0, 1 - ((0.03 - t) / 0.03) ** 2))
            left.append((x, cy + w)); right.append((x, cy - w))
        return left + right[::-1]

    body_c = (238, 237, 240) if LT else (150, 120, 95)      # perlamutrinė balta / metalinė mėlyna-pilka (BGR)
    dark_c = (35, 32, 30); glass_c = (60, 45, 35)
    road_c, lane_c = ((214, 211, 208), (252, 252, 252)) if LT else ((58, 58, 60), (215, 215, 215))
    line_c = (175, 172, 170) if LT else (205, 195, 185)
    # kelias: asfaltas su tekstūra ir eismo juostų linijos
    rng = np.random.default_rng(3)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (Hd, Wd)).astype(np.float32), (0, 0), 1.2 * K)
    img[:] = (np.array(road_c, np.float32) + (3 if LT else 6) * noise[..., None])
    al[:] = 1.0
    for ly in (cy + 1.75, cy - 1.75):
        x = CAR_FRONT + 1.2
        while x > CAR_REAR - 1.5:
            cv2.line(img, P(x, ly), P(x - 1.0, ly), lane_c, int(0.12 * SCALE * K), cv2.LINE_AA)
            x -= 2.0
    # šešėlis
    fill(poly(outline(CAR_FRONT + 0.05, CAR_REAR - 0.05, 0.85, 0.95, 0.9)), (0, 0, 0), 0.3 if LT else 0.55, blur=5 if LT else 4)
    # ratai (išsikiša šiek tiek)
    for wx in (1.3, -1.5):
        for sd in (1, -1):
            yc = cy + sd * (hw - 0.03)
            fill(poly([(wx + 0.33, yc - 0.12), (wx + 0.33, yc + 0.12), (wx - 0.33, yc + 0.12), (wx - 0.33, yc - 0.12)]), (20, 20, 20))
    # kebulas
    body = outline(CAR_FRONT, CAR_REAR, 0.72, hw, 0.78)
    bm = np.zeros((Hd, Wd), np.uint8); cv2.fillPoly(bm, [poly(body)], 255, cv2.LINE_AA)
    dist = cv2.distanceTransform((bm > 127).astype(np.uint8), cv2.DIST_L2, 5)
    shade = np.clip(dist / (0.45 * SCALE * K), 0, 1) ** 0.6             # kraštai tamsesni, vidurys šviesesnis
    col = np.array(body_c, np.float32)[None, None, :] * ((0.72 + 0.32 * shade[..., None]) if LT else (0.55 + 0.6 * shade[..., None]))
    m = cv2.GaussianBlur(bm.astype(np.float32) / 255, (0, 0), 0.4 * K)
    img[:] = img * (1 - m[..., None]) + np.clip(col, 0, 255) * m[..., None]
    # blizgesio juosta (atspindys) išilgai automobilio
    fill(poly(outline(CAR_FRONT - 0.3, CAR_REAR + 0.3, 0.12, 0.2, 0.14)), (255, 255, 255) if LT else (215, 195, 175), 0.35, blur=5)
    # kontūras
    cv2.polylines(img, [poly(body)], True, line_c, max(1, K // 2), cv2.LINE_AA)
    # durelių tarpai
    for xg in (0.35, -0.75):
        for sd in (1, -1):
            cv2.line(img, P(xg, cy + sd * (hw - 0.02)), P(xg, cy + sd * (hw - 0.13)), dark_c, K // 2, cv2.LINE_AA)
    # stiklai: priekinis, stogas, galinis, šoniniai
    ws = poly([(1.1, cy + 0.62), (1.1, cy - 0.62), (0.5, cy - 0.70), (0.5, cy + 0.70)])
    rw = poly([(-1.05, cy + 0.66), (-1.05, cy - 0.66), (-1.55, cy - 0.58), (-1.55, cy + 0.58)])
    fill(ws, glass_c); fill(rw, glass_c)
    for sd in (1, -1):
        fill(poly([(0.5, cy + sd * 0.70), (0.5, cy + sd * 0.80), (-1.05, cy + sd * 0.79), (-1.05, cy + sd * 0.66)]), glass_c)
    # stiklų gradientas (šviesesnis link stogo)
    for sh, toward in ((ws, -1), (rw, 1)):
        gm = np.zeros((Hd, Wd), np.float32); cv2.fillPoly(gm, [sh], 1.0, cv2.LINE_AA)
        ys = np.linspace(0, 1, Hd, dtype=np.float32)[:, None]
        y1, y2 = sh[:, 1].min() / Hd, sh[:, 1].max() / Hd
        t = np.clip((ys - y1) / max(1e-6, y2 - y1), 0, 1)
        t = t if toward > 0 else 1 - t
        light = (gm * (0.45 * (1 - t)))[..., None]
        img[:] = img * (1 - light) + np.array([140, 115, 95], np.float32) * light
    # stiklo atspindžiai
    for sh in (ws, rw):
        x1, y1 = sh.min(axis=0); x2, y2 = sh.max(axis=0)
        cv2.line(img, (int(x1 + (x2 - x1) * 0.15), int(y2 - 2 * K)), (int(x1 + (x2 - x1) * 0.45), int(y1 + 2 * K)), (120, 100, 85), K, cv2.LINE_AA)
    # stogas
    roof = poly([(0.5, cy + 0.68), (0.5, cy - 0.68), (-1.05, cy - 0.64), (-1.05, cy + 0.64)])
    fill(roof, (62, 50, 44) if LT else (160, 132, 108))          # šviesiame stiliuje – panoraminis stiklinis stogas
    cv2.polylines(img, [roof], True, (120, 100, 85), max(1, K // 2), cv2.LINE_AA)
    # kapoto linijos
    for sd in (1, -1):
        cv2.line(img, P(2.05, cy + sd * 0.3), P(1.15, cy + sd * 0.45), (200, 198, 200) if LT else (120, 98, 78), K // 2, cv2.LINE_AA)
    # grotelės ir žibintai
    fill(poly([(2.17, cy + 0.32), (2.17, cy - 0.32), (2.1, cy - 0.3), (2.1, cy + 0.3)]), (25, 25, 25))
    for sd in (1, -1):
        fill(poly([(2.12, cy + sd * 0.38), (2.05, cy + sd * 0.7), (1.93, cy + sd * 0.66), (1.98, cy + sd * 0.36)]), (230, 240, 245))
        fill(poly([(-2.43, cy + sd * 0.4), (-2.4, cy + sd * 0.74), (-2.3, cy + sd * 0.74), (-2.33, cy + sd * 0.4)]), (30, 30, 190))
    # veidrodėlių korpusai (nejuda, sukasi tik stiklas)
    for key in ("L", "R"):
        sd = 1 if key == "L" else -1
        m, _, _ = _mirror_geometry(key, NOMINAL)
        _, g0, _ = _mirror_geometry(key, NOMINAL)
        edge = cy + sd * hw
        c = np.array([m[0], edge + sd * 0.2])
        if np.dot(g0, [0, sd]) < 0: g0 = -g0
        n0 = np.array([-g0[1], g0[0]])
        if n0[0] > 0: n0 = -n0
        inner = c - g0 * 0.13
        fill(poly([inner - n0 * 0.02, inner - n0 * 0.12, (inner[0] + 0.1, edge - sd * 0.03), (inner[0] - 0.02, edge - sd * 0.03)]), dark_c)
        hwm, dep, pts = 0.15, 0.12, []
        for k in range(21):
            pts.append(c + g0 * (-hwm + 2 * hwm * k / 20))
        for k in range(21):
            sv = hwm - 2 * hwm * k / 20
            pts.append(c + g0 * sv - n0 * (0.02 + dep * math.sqrt(max(0.0, 1 - (sv / hwm) ** 2)) ** 0.7))
        hp = poly([tuple(p) for p in pts])
        fill(hp, body_c)
        cv2.polylines(img, [hp], True, line_c, max(1, K // 2), cv2.LINE_AA)
        # juodas stiklo rėmelis
        cv2.line(img, P(*(c + g0 * 0.14)), P(*(c - g0 * 0.14)), dark_c, int(1.5 * K), cv2.LINE_AA)
    spr = cv2.resize(img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(al, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)[..., None]
    _SPRITE = (spr, alpha)
    return _SPRITE


def draw_panel(img, mirrors, proposal, x0, y0):
    """Vaizdas iš viršaus nurodytoje vietoje. Grąžina etikečių vietas (tekstui piešti)."""
    ox, oy = x0 + PANEL_W // 2, y0 + PANEL_TOP + int(CAR_FRONT * SCALE)
    spr, alpha = car_sprite()
    roi = img[y0:y0 + PANEL_H, x0:x0 + PANEL_W]
    roi[:] = (roi * (1 - alpha) + spr * alpha).astype(roi.dtype)
    labels = {"priekis": (ox, y0 + 18)}
    for key in ("L", "R"):
        side = 1 if key == "L" else -1
        m, g, r = _mirror_geometry(key, mirrors.angle)
        _, g0, _ = _mirror_geometry(key, NOMINAL)                 # korpusas nesisuka, sukasi tik stiklas
        edge = CAR_CENTER_Y + side * CAR_HALF_W
        c = np.array([m[0], edge + side * 0.2])                   # korpuso centras (už kebulo)
        if np.dot(g0, [0, side]) < 0: g0 = -g0                    # g0 rodo į išorę
        n0 = np.array([-g0[1], g0[0]])
        if n0[0] > 0: n0 = -n0                                    # n0 rodo atgal (į vairuotoją)
        cp = np.array(_to_px(*c, ox, oy))
        # matymo laukas: šviesus kūgis, blunkantis tolstant
        ang = math.atan2(r[1], r[0]); L = 3.2; pts = [cp]
        for da in (-8, 8):
            a = ang + math.radians(da)
            pts.append(np.array(_to_px(c[0] + L * math.cos(a), c[1] + L * math.sin(a), ox, oy)))
        mask = np.zeros((PANEL_H, PANEL_W), np.float32)
        cv2.fillPoly(mask, [np.array(pts, np.int32) - [x0, y0]], 1.0, cv2.LINE_AA)
        yy, xx = np.mgrid[0:PANEL_H, 0:PANEL_W].astype(np.float32)
        far = np.array(_to_px(c[0] + L * math.cos(ang), c[1] + L * math.sin(ang), ox, oy), np.float32) - [x0, y0]
        d = far - (cp - [x0, y0]); tt = ((xx - (cp[0] - x0)) * d[0] + (yy - (cp[1] - y0)) * d[1]) / (d @ d)
        mask *= np.clip(0.6 * (1 - tt), 0, 0.6)
        roi = img[y0:y0 + PANEL_H, x0:x0 + PANEL_W]
        cone_c = (255, 150, 40) if THEME == "light" else (60, 200, 255)
        roi[:] = (roi * (1 - mask[..., None]) + np.array(cone_c, np.float32) * mask[..., None]).astype(roi.dtype)
        cv2.line(img, _to_px(0, 0, ox, oy), tuple(int(v) for v in cp), (150, 150, 150) if THEME == "light" else (110, 110, 110), 1, cv2.LINE_AA)
        # pasiūlyta padėtis (plona oranžinė) ir tikras stiklas (šviesiai mėlynas)
        gc = c + n0 * 0.015
        if proposal is not None:
            _, gp, _ = _mirror_geometry(key, proposal)
            lt = THEME == "light"
            cv2.line(img, _to_px(*(gc + gp * 0.16), ox, oy), _to_px(*(gc - gp * 0.16), ox, oy),
                     (0, 149, 255) if lt else (0, 165, 255), 5 if lt else 1, cv2.LINE_AA)
        cv2.line(img, _to_px(*(gc + g * 0.13), ox, oy), _to_px(*(gc - g * 0.13), ox, oy), (40, 36, 34) if THEME == "light" else (255, 240, 210), 2 if THEME == "light" else 3, cv2.LINE_AA)
        labels[key] = (int(cp[0]) + (-46 if key == "L" else 46), int(cp[1]) - 30)
    cv2.circle(img, _to_px(0, 0, ox, oy), 7, (255, 122, 0) if THEME == "light" else (190, 205, 235), -1, cv2.LINE_AA)       # vairuotojo galva
    if THEME == "light":
        cv2.circle(img, _to_px(0, 0, ox, oy), 7, (255, 255, 255), 2, cv2.LINE_AA)
    return labels


def load_model():
    """Ikelia apmokyta modeli; jei nepavyksta (pvz., kita scikit-learn versija) - greitai apmoko is naujo."""
    try:
        return joblib.load(ROOT / "models" / "hybrid_model.joblib")["model"]
    except Exception as e:  # noqa: BLE001
        print(f"Modelio failas netinka ({e}). Apmokoma is naujo...")
        from features import clean
        from geometry import TARGETS
        from models import HybridMirrorModel
        df = build_features(clean(pd.read_csv(ROOT / "data" / "dataset.csv")))
        return HybridMirrorModel(alpha=0.1).fit(df, df[[t + "_pref" for t in TARGETS]].to_numpy())


# ---------------- Vartotojo sąsaja ----------------
UI_W, UI_H = 1280, 720
COL = {"bg": (24, 20, 17), "card": (40, 34, 30), "card2": (48, 41, 36), "border": (66, 58, 52),
       "text": (240, 238, 236), "muted": (160, 152, 146), "amber": (40, 180, 255), "green": (110, 205, 95),
       "blue": (240, 170, 70), "red": (80, 80, 235), "gray": (150, 145, 140), "accent": (240, 170, 70)}
_FONTS = {}


def font(size, bold=False):
    """Tikras šriftas su lietuviškomis raidėmis (Windows: Segoe UI / Arial, Linux: DejaVu)."""
    from PIL import ImageFont
    key = (size, bold)
    if key not in _FONTS:
        names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
                 else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
        f = None
        for n in names:
            try:
                f = ImageFont.truetype(n, size); break
            except OSError:
                continue
        _FONTS[key] = f or ImageFont.load_default()
    return _FONTS[key]


def rrect(img, x1, y1, x2, y2, r, color, thick=-1):
    """Stačiakampis suapvalintais kampais."""
    if thick < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        for (p, q) in (((x1 + r, y1), (x2 - r, y1)), ((x1 + r, y2), (x2 - r, y2)),
                       ((x1, y1 + r), (x1, y2 - r)), ((x2, y1 + r), (x2, y2 - r))):
            cv2.line(img, p, q, color, thick, cv2.LINE_AA)
        for (cx, cy, a0) in ((x1 + r, y1 + r, 180), (x2 - r, y1 + r, 270), (x2 - r, y2 - r, 0), (x1 + r, y2 - r, 90)):
            cv2.ellipse(img, (cx, cy), (r, r), a0, 0, 90, color, thick, cv2.LINE_AA)


def card(img, x1, y1, x2, y2):
    rrect(img, x1, y1, x2, y2, 10, COL["card"])
    rrect(img, x1, y1, x2, y2, 10, COL["border"], 1)


def draw_texts(img, texts):
    """texts: (x, y, tekstas, dydis, spalva BGR, paryškintas, lygiavimas 'l'/'c'/'r')."""
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    for x, y, t, size, color, bold, al in texts:
        f = font(size, bold)
        w = dr.textlength(t, font=f)
        xx = x - w / 2 if al == "c" else x - w if al == "r" else x
        dr.text((xx, y), t, font=f, fill=(color[2], color[1], color[0]))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def fmt(v):
    return f"{v:+.2f}°".replace(".", ",").replace("-", "−")


def icon(img, kind, cx, cy, color, t=0.0):
    """Paprastos ikonos būsenos kortelei."""
    cv2.circle(img, (cx, cy), 20, tuple(int(c * 0.35) for c in color), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 20, color, 2, cv2.LINE_AA)
    if kind == "ok":
        cv2.polylines(img, [np.array([[cx - 9, cy], [cx - 3, cy + 7], [cx + 10, cy - 7]], np.int32)], False, color, 3, cv2.LINE_AA)
    elif kind == "warn":
        cv2.line(img, (cx, cy - 10), (cx, cy + 3), color, 3, cv2.LINE_AA); cv2.circle(img, (cx, cy + 9), 2, color, -1, cv2.LINE_AA)
    elif kind == "stop":
        cv2.rectangle(img, (cx - 7, cy - 7), (cx + 7, cy + 7), color, -1)
    elif kind == "busy":
        a0 = int((t * 360) % 360)
        cv2.ellipse(img, (cx, cy), (10, 10), a0, 0, 270, color, 3, cv2.LINE_AA)
    elif kind == "calib":
        cv2.circle(img, (cx, cy), 9, color, 2, cv2.LINE_AA)
        for dx, dy in ((0, -14), (0, 14), (-14, 0), (14, 0)):
            cv2.line(img, (cx + dx // 2, cy + dy // 2), (cx + dx, cy + dy), color, 2, cv2.LINE_AA)
    else:
        cv2.circle(img, (cx, cy), 4, color, -1, cv2.LINE_AA)


def section(T, x, y, text):
    T.append((x, y, text.upper(), 11, COL["muted"], True, "l"))


def render_ui(view, st, mirrors):
    """Visas programos langas: antraštė, kameros vaizdas, būsena, kampai, vaizdas iš viršaus, klavišai."""
    ui = np.full((UI_H, UI_W, 3), COL["bg"], np.uint8)
    # švelnus gradientas fone
    grad = np.linspace(1.0, 0.82, UI_H, dtype=np.float32)[:, None, None]
    ui = (ui.astype(np.float32) * grad).astype(np.uint8)
    T = []
    # ---- antraštė ----
    # meniu mygtukas (trys linijos)
    hb = BTN["menu"]
    rrect(ui, *hb, 10, COL["accent"] if UI["console"] else COL["card2"])
    rrect(ui, *hb, 10, COL["border"], 1)
    for dy in (-7, 0, 7):
        cv2.line(ui, (hb[0] + 10, (hb[1] + hb[3]) // 2 + dy), (hb[2] - 10, (hb[1] + hb[3]) // 2 + dy),
                 (25, 22, 20) if UI["console"] else COL["text"], 2, cv2.LINE_AA)
    rrect(ui, 72, 16, 108, 52, 10, COL["accent"])
    cv2.ellipse(ui, (90, 34), (11, 8), -15, 0, 360, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(ui, (81, 41), (76, 47), (255, 255, 255), 2, cv2.LINE_AA)
    T.append((120, 13, "Išmanusis šoninių veidrodėlių reguliavimas", 21, COL["text"], True, "l"))
    T.append((120, 40, "Demonstracinė programa  ·  Tema Nr. 10  ·  DI projektas", 12, COL["muted"], False, "l"))
    chips = [(st["detector"], COL["gray"], False),
             (f"{st['ms']:.0f} ms / vaizdas" if st["ms"] else "– ms", COL["gray"], False),
             (f"Profilis {st['profile']}  ·  {st['corrections']} pat.", COL["accent"], False),
             ("● Stovi" if st["stopped"] else "● Važiuoja", COL["green"] if st["stopped"] else COL["red"], True)]
    xr = UI_W - 24
    for text, c, bold in reversed(chips):
        w = int(font(12, bold).getlength(text)) + 26
        rrect(ui, xr - w, 22, xr, 48, 13, COL["card"]); rrect(ui, xr - w, 22, xr, 48, 13, c, 1)
        T.append((xr - w // 2, 27, text, 12, c, bold, "c")); xr -= w + 8
    cv2.line(ui, (24, 64), (UI_W - 24, 64), COL["border"], 1, cv2.LINE_AA)
    # ---- kameros vaizdas (suapvalinti kampai) ----
    cx1, cy1, cw, ch = 24, 78, 800, 600
    h, w = view.shape[:2]; sc = min(cw / w, ch / h)
    vw, vh = int(w * sc), int(h * sc); vx, vy = cx1 + (cw - vw) // 2, cy1 + (ch - vh) // 2
    vid = cv2.resize(view, (vw, vh), interpolation=cv2.INTER_AREA)
    m = np.zeros((vh, vw), np.uint8); rrect(m, 0, 0, vw - 1, vh - 1, 14, 255)
    roi = ui[vy:vy + vh, vx:vx + vw]; roi[m > 0] = vid[m > 0]
    rrect(ui, vx, vy, vx + vw - 1, vy + vh - 1, 14, COL["border"], 1)
    # veido rėmelis (HUD)
    if len(st["points"]) == 4:
        P = [(vx + px * sc, vy + py * sc) for px, py in st["points"]]
        (lx, ly), (rx, ry), (fx, fy), (chx, chy) = P
        ipd = abs(rx - lx); fh = chy - fy
        bx1, bx2 = (lx + rx) / 2 - 1.45 * ipd, (lx + rx) / 2 + 1.45 * ipd
        by1, by2 = fy - 0.35 * fh, chy + 0.08 * fh
        bx1, bx2, by1, by2 = int(bx1), int(bx2), int(by1), int(by2)
        L, col = 22, st["color"]
        for (x, y, dx, dy) in ((bx1, by1, 1, 1), (bx2, by1, -1, 1), (bx1, by2, 1, -1), (bx2, by2, -1, -1)):
            cv2.line(ui, (x, y), (x + dx * L, y), col, 3, cv2.LINE_AA); cv2.line(ui, (x, y), (x, y + dy * L), col, 3, cv2.LINE_AA)
        tag = f"Vairuotojas  ·  profilis {st['profile']}"
        tw = int(font(12, True).getlength(tag)) + 18
        rrect(ui, bx1, by1 - 30, bx1 + tw, by1 - 8, 6, col)
        T.append((bx1 + 9, by1 - 28, tag, 12, (25, 22, 20), True, "l"))
        cv2.line(ui, (int(lx), int(ly)), (int(rx), int(ry)), (255, 255, 255), 1, cv2.LINE_AA)
        for (px, py) in P:
            cv2.circle(ui, (int(px), int(py)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(ui, (int(px), int(py)), 4, col, -1, cv2.LINE_AA)
    if st["pose"] is not None:
        txt = f"Galvos posūkis {st['pose'][0]:+.0f}°   ·   polinkis {st['pose'][1]:+.0f}°".replace("-", "−")
        tw = int(font(12).getlength(txt)) + 24
        rrect(ui, vx + 14, vy + vh - 40, vx + 14 + tw, vy + vh - 14, 13, (18, 16, 14))
        T.append((vx + 26, vy + vh - 36, txt, 12, COL["text"], False, "l"))
    if st["toast"]:
        tw = int(font(14, True).getlength(st["toast"])) + 36
        rrect(ui, vx + vw // 2 - tw // 2, vy + 16, vx + vw // 2 + tw // 2, vy + 48, 16, COL["green"])
        T.append((vx + vw // 2, vy + 22, st["toast"], 14, (20, 30, 20), True, "c"))
    # ---- šoninė juosta ----
    sx1, sx2 = 846, UI_W - 24
    # būsena
    card(ui, sx1, 78, sx2, 162)
    icon(ui, st["icon"], sx1 + 40, 120, st["color"], time.time())
    T.append((sx1 + 74, 92, st["title"], 19, st["color"], True, "l"))
    T.append((sx1 + 74, 121, st["sub"], 13, COL["muted"], False, "l"))
    if st.get("progress") is not None:
        x1b, x2b = sx1 + 74, sx2 - 20
        rrect(ui, x1b, 146, x2b, 151, 2, COL["border"])
        rrect(ui, x1b, 146, x1b + max(6, int((x2b - x1b) * st["progress"])), 151, 2, st["color"])
    # kampai
    card(ui, sx1, 174, sx2, 318)
    section(T, sx1 + 18, 186, "Veidrodėlių kampai")
    cols = [sx1 + 18, sx1 + 182, sx1 + 262, sx1 + 342]
    for c, t in zip(cols[1:], ("Dabar", "Siūloma", "Skirtumas")):
        T.append((c, 206, t, 11, COL["muted"], False, "l"))
    names = ["Kairysis  ↔", "Kairysis  ↕", "Dešinysis  ↔", "Dešinysis  ↕"]
    for i, nm in enumerate(names):
        yy = 226 + i * 22
        if i % 2 == 0:
            rrect(ui, sx1 + 10, yy - 3, sx2 - 10, yy + 18, 5, COL["card2"])
        T.append((cols[0], yy, nm, 13, COL["text"], False, "l"))
        T.append((cols[1], yy, fmt(mirrors.angle[i]), 13, COL["text"], False, "l"))
        if st["target"] is not None:
            dv = st["target"][i] - mirrors.angle[i]; big = abs(dv) > TOL
            c = COL["amber"] if big else COL["green"]
            T.append((cols[2], yy, fmt(st["target"][i]), 13, c, big, "l"))
            pill = fmt(dv)
            pw = int(font(11, True).getlength(pill)) + 14
            rrect(ui, cols[3], yy, cols[3] + pw, yy + 16, 8, tuple(int(v * 0.35) for v in c))
            T.append((cols[3] + pw // 2, yy + 1, pill, 11, c, True, "c"))
        else:
            T.append((cols[2], yy, "–", 13, COL["muted"], False, "l"))
    # vaizdas iš viršaus
    card(ui, sx1, 330, sx2, 678)
    section(T, sx1 + 18, 342, "Vaizdas iš viršaus")
    px0, py0 = sx1 + (sx2 - sx1 - PANEL_W) // 2, 362
    pm = np.zeros((PANEL_H, PANEL_W), np.uint8); rrect(pm, 0, 0, PANEL_W - 1, PANEL_H - 1, 10, 255)
    tmp = ui.copy()
    labels = draw_panel(tmp, mirrors, st["target"], px0, py0)
    roi = ui[py0:py0 + PANEL_H, px0:px0 + PANEL_W]; roi[pm > 0] = tmp[py0:py0 + PANEL_H, px0:px0 + PANEL_W][pm > 0]
    rrect(ui, px0, py0, px0 + PANEL_W - 1, py0 + PANEL_H - 1, 10, COL["border"], 1)
    T.append((labels["priekis"][0], labels["priekis"][1] - 8, "↑ priekis", 11, (215, 215, 215), False, "c"))
    for k, nm in (("L", "Kairysis"), ("R", "Dešinysis")):
        lw = int(font(11, True).getlength(nm)) + 14
        x, y = labels[k]
        rrect(ui, x - lw // 2, y - 2, x + lw // 2, y + 16, 8, (25, 22, 20))
        T.append((x, y, nm, 11, COL["text"], True, "c"))
    cv2.circle(ui, (sx1 + 24, 664), 5, (60, 200, 255), -1, cv2.LINE_AA)
    T.append((sx1 + 36, 656, f"ką matote veidrodėlyje   ·   pokyčiai ekrane padidinti ×{ZOOM}", 11, COL["muted"], False, "l"))
    # ---- klavišai ----
    keys = [("C", "kalibruoti"), ("ENTER", "patvirtinti"), ("V", "stovi / važiuoja"), ("WASD · IJKL", "rankinis"),
            ("P", "išsaugoti"), ("R", "išvalyti"), ("1–3", "profilis"), ("M", "meniu"), ("Q", "išeiti")]
    x = 24
    for k, lab in keys:
        kw = int(font(11, True).getlength(k)) + 16
        rrect(ui, x, 692, x + kw, 712, 5, COL["card2"]); rrect(ui, x, 692, x + kw, 712, 5, COL["border"], 1)
        cv2.line(ui, (x + 3, 712), (x + kw - 3, 712), (20, 18, 16), 2)
        T.append((x + kw // 2, 694, k, 11, COL["text"], True, "c"))
        T.append((x + kw + 7, 694, lab, 12, COL["muted"], False, "l"))
        x += kw + 14 + int(font(12).getlength(lab)) + 16
    draw_texts(ui, T)
    if UI["console"]:
        T2 = []
        draw_console(ui, T2, st)
        draw_texts(ui, T2)
    return ui


# ---------------- Šviesus „stiklo“ stilius ----------------
COL_LIGHT = {"bg": (246, 243, 241), "card": (255, 255, 255), "card2": (240, 238, 236), "border": (226, 222, 220),
             "text": (30, 28, 28), "muted": (92, 88, 86), "amber": (10, 149, 255), "green": (89, 190, 52),
             "blue": (255, 122, 0), "red": (48, 59, 255), "gray": (147, 142, 142), "accent": (255, 122, 0)}
COL_DARK = dict(COL)


def set_theme(name):
    """Perjungia stilių: "light" – šviesus stiklo, "dark" – tamsus."""
    global THEME, _SPRITE
    THEME, _SPRITE = name, None
    COL.update(COL_LIGHT if name == "light" else COL_DARK)


set_theme(THEME)


def _rmask(w, h, r):
    m = np.zeros((h, w), np.uint8); rrect(m, 0, 0, w - 1, h - 1, r, 255)
    return m.astype(np.float32) / 255


def glass(ui, x1, y1, x2, y2, r=22, a=0.74, tint=(255, 255, 255), blur=14, shadow=True, edge=True, fade=True):
    """Matinio stiklo plytelė: fonas po ja sulieamas, uždengiamas balta spalva, švelnus šešėlis ir kraštas."""
    w, h = x2 - x1, y2 - y1
    if shadow:
        pad = 24
        sx1, sy1, sx2, sy2 = max(0, x1 - pad), max(0, y1 - pad + 8), min(UI_W, x2 + pad), min(UI_H, y2 + pad + 8)
        sm = np.zeros((sy2 - sy1, sx2 - sx1), np.float32)
        rrect(sm, x1 - sx1, y1 - sy1 + 8, x2 - sx1, y2 - sy1 + 4, r, 1.0)
        sm = cv2.GaussianBlur(sm, (0, 0), 10) * 0.10
        roi = ui[sy1:sy2, sx1:sx2].astype(np.float32)
        ui[sy1:sy2, sx1:sx2] = (roi * (1 - sm[..., None])).astype(np.uint8)
    roi = ui[y1:y2, x1:x2]
    m = _rmask(w, h, r)[..., None]
    base = cv2.GaussianBlur(roi, (0, 0), blur).astype(np.float32) if blur else roi.astype(np.float32)
    if FADE and fade:      # balta stiklo danga silpnėja žemyn – pereina į juodą
        rows = (np.arange(y1, y2, dtype=np.float32) / UI_H)
        a = (a * (1.0 - 0.85 * rows ** 0.9))[:, None, None]
    out = base * (1 - a) + np.array(tint, np.float32) * a
    ui[y1:y2, x1:x2] = (roi * (1 - m) + out * m).astype(np.uint8)
    if edge:
        rrect(ui, x1, y1, x2 - 1, y2 - 1, r, (255, 255, 255), 1)


def paste_round(ui, img, x, y, r):
    h, w = img.shape[:2]
    m = _rmask(w, h, r)[..., None]
    roi = ui[y:y + h, x:x + w].astype(np.float32)
    ui[y:y + h, x:x + w] = (roi * (1 - m) + img.astype(np.float32) * m).astype(np.uint8)


def pill(ui, T, x, y, text, size=12, fg=None, bg=(255, 255, 255), bold=True, a=0.75, dot=None, al="l", h=24):
    """Kapsulė su tekstu (ir, jei reikia, spalvotu tašku)."""
    tw = int(font(size, bold).getlength(text)) + 24 + (14 if dot else 0)
    if al == "c": x -= tw // 2
    if al == "r": x -= tw
    glass(ui, x, y, x + tw, y + h, h // 2, a, bg, blur=8, shadow=False)
    tx = x + 12
    if dot:
        cv2.circle(ui, (tx + 4, y + h // 2), 4, dot, -1, cv2.LINE_AA); tx += 14
    T.append((tx, y + (h - size) // 2 - 2, text, size, fg or COL["text"], bold, "l"))
    return tw


def glyph(ui, kind, cx, cy, color, t=0.0):
    """Būsenos ikona: spalvotas skritulys su baltu simboliu."""
    cv2.circle(ui, (cx, cy), 22, color, -1, cv2.LINE_AA)
    wcol = (255, 255, 255)
    if kind == "ok":
        cv2.polylines(ui, [np.array([[cx - 9, cy], [cx - 3, cy + 7], [cx + 10, cy - 7]], np.int32)], False, wcol, 3, cv2.LINE_AA)
    elif kind == "warn":
        cv2.line(ui, (cx, cy - 10), (cx, cy + 3), wcol, 3, cv2.LINE_AA); cv2.circle(ui, (cx, cy + 9), 2, wcol, -1, cv2.LINE_AA)
    elif kind == "stop":
        cv2.rectangle(ui, (cx - 7, cy - 7), (cx + 7, cy + 7), wcol, -1)
    elif kind == "busy":
        cv2.ellipse(ui, (cx, cy), (10, 10), int((t * 360) % 360), 0, 270, wcol, 3, cv2.LINE_AA)
    elif kind == "calib":
        cv2.circle(ui, (cx, cy), 8, wcol, 2, cv2.LINE_AA)
        for dx, dy in ((0, -14), (0, 14), (-14, 0), (14, 0)):
            cv2.line(ui, (cx + dx // 2, cy + dy // 2), (cx + dx, cy + dy), wcol, 2, cv2.LINE_AA)
    else:
        cv2.circle(ui, (cx, cy), 5, wcol, -1, cv2.LINE_AA)


def render_ui_glass(view, st, mirrors):
    # ---- fonas: stipriai sulietas kameros vaizdas, praskaidrintas (kaip telefono valdymo centre) ----
    small = cv2.resize(view, (UI_W // 10, UI_H // 10), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 4)
    bg = cv2.resize(small, (UI_W, UI_H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    yy, xx = np.mgrid[0:UI_H, 0:UI_W].astype(np.float32)
    if FADE:               # balta viršuje → juoda apačioje (įstrižai)
        t = np.clip((yy / UI_H) * 1.15 + (xx / UI_W) * 0.3 - 0.3, 0, 1)
        t = (t * t * (3 - 2 * t))[..., None]
        tint = np.array([248, 244, 242], np.float32) * (1 - t) + np.array([14, 12, 12], np.float32) * t
        ui = (bg * 0.14 + tint * 0.86).clip(0, 255).astype(np.uint8)
    else:
        t = (xx / UI_W * 0.6 + yy / UI_H * 0.4)[..., None]
        tint = np.array([250, 236, 226], np.float32) * (1 - t) + np.array([238, 232, 250], np.float32) * t
        ui = (bg * 0.2 + tint * 0.8).clip(0, 255).astype(np.uint8)
    T = []
    # ---- antraštė ----
    hb = BTN["menu"] = (24, 14, 68, 58)
    glass(ui, *hb, 22, 0.9 if not UI["console"] else 1.0, (255, 255, 255) if not UI["console"] else COL["accent"], blur=0)
    lc = (255, 255, 255) if UI["console"] else COL["text"]
    for dy in (-7, 0, 7):
        cv2.line(ui, (hb[0] + 14, 36 + dy), (hb[2] - 14, 36 + dy), lc, 2, cv2.LINE_AA)
    T.append((84, 12, "Išmanusis šoninių veidrodėlių reguliavimas", 22, COL["text"], True, "l"))
    T.append((84, 41, "Demonstracinė programa  ·  Tema Nr. 10  ·  DI projektas", 12, COL["muted"], False, "l"))
    xr = UI_W - 24
    chips = [("● Stovi" if st["stopped"] else "● Važiuoja", COL["green"] if st["stopped"] else COL["red"]),
             (f"Profilis {st['profile']}  ·  {st['corrections']} pat.", COL["accent"]),
             (f"{st['ms']:.0f} ms" if st["ms"] else "…", None),
             (st["detector"].replace(" Face Landmarker", ""), None)]
    for text, c in chips:
        txt = text.replace("● ", "")
        w = pill(ui, T, xr, 22, txt, 12, c or COL["text"], dot=c if text.startswith("●") else None, al="r", h=26, a=0.7)
        xr -= w + 8
    # ---- kamera ----
    cx1, cy1, cw, ch = 24, 76, 800, 600
    h, w = view.shape[:2]; sc = min(cw / w, ch / h)
    vw, vh = int(w * sc), int(h * sc); vx, vy = cx1 + (cw - vw) // 2, cy1 + (ch - vh) // 2
    glass(ui, vx - 1, vy - 1, vx + vw + 1, vy + vh + 1, 27, 0.0, blur=0, edge=False)  # tik šešėlis
    paste_round(ui, cv2.resize(view, (vw, vh), interpolation=cv2.INTER_AREA), vx, vy, 26)
    rrect(ui, vx, vy, vx + vw - 1, vy + vh - 1, 26, (255, 255, 255), 2)
    if len(st["points"]) == 4:
        P = [(vx + px * sc, vy + py * sc) for px, py in st["points"]]
        (lx, ly), (rx, ry), (fx, fy), (chx, chy) = P
        ipd = abs(rx - lx); fh = chy - fy
        bx1, bx2 = int((lx + rx) / 2 - 1.45 * ipd), int((lx + rx) / 2 + 1.45 * ipd)
        by1, by2 = int(fy - 0.35 * fh), int(chy + 0.08 * fh)
        col = st["color"]; L = 26
        for (x, y, dx, dy) in ((bx1, by1, 1, 1), (bx2, by1, -1, 1), (bx1, by2, 1, -1), (bx2, by2, -1, -1)):
            cv2.line(ui, (x + dx * 10, y), (x + dx * L, y), (255, 255, 255), 3, cv2.LINE_AA)
            cv2.line(ui, (x, y + dy * 10), (x, y + dy * L), (255, 255, 255), 3, cv2.LINE_AA)
            a0 = {(1, 1): 180, (-1, 1): 270, (-1, -1): 0, (1, -1): 90}[(dx, dy)]
            cv2.ellipse(ui, (x + dx * 10, y + dy * 10), (10, 10), a0, 0, 90, (255, 255, 255), 3, cv2.LINE_AA)
        pill(ui, T, bx1, by1 - 34, f"Vairuotojas  ·  profilis {st['profile']}", 12, COL["text"], dot=col, h=26, a=0.85)
        cv2.line(ui, (int(lx), int(ly)), (int(rx), int(ry)), (255, 255, 255), 1, cv2.LINE_AA)
        for (px, py) in P:
            cv2.circle(ui, (int(px), int(py)), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(ui, (int(px), int(py)), 3, col, -1, cv2.LINE_AA)
    if st["pose"] is not None:
        txt = f"Galvos posūkis {st['pose'][0]:+.0f}°   ·   polinkis {st['pose'][1]:+.0f}°".replace("-", "−")
        pill(ui, T, vx + 16, vy + vh - 46, txt, 12, COL["text"], bold=False, h=30, a=0.72)
    if st["toast"]:
        pill(ui, T, vx + vw // 2, vy + 18, st["toast"], 13, (255, 255, 255), bg=COL["green"], a=0.92, al="c", h=30)
    # ---- dešinė pusė ----
    sx1, sx2 = 846, UI_W - 24
    glass(ui, sx1, 76, sx2, 168, 24)
    glyph(ui, st["icon"], sx1 + 44, 122, st["color"], time.time())
    T.append((sx1 + 80, 94, st["title"], 19, COL["text"], True, "l"))
    T.append((sx1 + 80, 123, st["sub"], 13, COL["muted"], False, "l"))
    if st.get("progress") is not None:
        x1b, x2b = sx1 + 80, sx2 - 24
        rrect(ui, x1b, 148, x2b, 153, 2, (225, 222, 220))
        rrect(ui, x1b, 148, x1b + max(6, int((x2b - x1b) * st["progress"])), 153, 2, st["color"])
    # kampai – 4 plytelės
    names = [("Kairysis", "↔ horizontaliai"), ("Kairysis", "↕ vertikaliai"), ("Dešinysis", "↔ horizontaliai"), ("Dešinysis", "↕ vertikaliai")]
    tw_, th_ = (sx2 - sx1 - 12) // 2, 92
    order = [0, 2, 1, 3]          # kairė kolona – kairysis, dešinė – dešinysis
    for slot, i in enumerate(order):
        x0 = sx1 + (slot % 2) * (tw_ + 12); y0 = 180 + (slot // 2) * (th_ + 12)
        glass(ui, x0, y0, x0 + tw_, y0 + th_, 22)
        T.append((x0 + 16, y0 + 12, names[i][0], 13, COL["text"], True, "l"))
        T.append((x0 + 16 + int(font(13, True).getlength(names[i][0])) + 6, y0 + 13, names[i][1], 11, COL["muted"], False, "l"))
        T.append((x0 + 16, y0 + 32, fmt(mirrors.angle[i]), 26, COL["text"], True, "l"))
        if st["target"] is not None:
            dv = st["target"][i] - mirrors.angle[i]; big = abs(dv) > TOL
            if st["stopped"]:
                c = COL["amber"] if big else COL["green"]
                T.append((x0 + 16, y0 + 68, "siūloma " + fmt(st["target"][i]), 11, COL["muted"], False, "l"))
                pill(ui, T, x0 + tw_ - 12, y0 + 64, fmt(dv), 11, (255, 255, 255), bg=c, a=0.95, al="r", h=20)
            else:                                  # važiuojant – pasiūlymas užrakintas (pilkas)
                T.append((x0 + 16, y0 + 68, "užrakinta važiuojant", 11, COL["muted"], False, "l"))
        else:
            T.append((x0 + 16, y0 + 68, "laukiama…", 11, COL["muted"], False, "l"))
    # vaizdas iš viršaus
    ty0 = 388
    glass(ui, sx1, ty0, sx2, 676, 24)
    px0, py0 = sx1 + (sx2 - sx1 - PANEL_W) // 2, ty0 + (288 - PANEL_H) // 2
    tmp = ui.copy()
    labels = draw_panel(tmp, mirrors, st["target"] if st["stopped"] else None, px0, py0)
    paste_round(ui, tmp[py0:py0 + PANEL_H, px0:px0 + PANEL_W], px0, py0, 18)
    pill(ui, T, px0 + 10, py0 + 10, "Vaizdas iš viršaus", 11, COL["text"], h=22, a=0.8)
    pill(ui, T, labels["priekis"][0], py0 + 8, "↑ priekis", 10, COL["muted"], bold=False, al="c", h=20, a=0.8)
    for k, nm in (("L", "Kairysis"), ("R", "Dešinysis")):
        x, y = labels[k]
        pill(ui, T, x, y - 4, nm, 11, COL["text"], al="c", h=22, a=0.85)
    pill(ui, T, px0 + PANEL_W // 2, py0 + PANEL_H - 32, f"ką matote  ·  oranžinė – siūloma padėtis  ·  pokyčiai ×{ZOOM}", 10,
         COL["muted"], bold=False, dot=(255, 150, 40), al="c", h=22, a=0.8)
    # ---- klavišai (apačioje, kaip „dokas“) ----
    keys = [("C", "kalibruoti"), ("ENTER", "patvirtinti"), ("V", "stovi / važiuoja"), ("WASD · IJKL", "rankinis"),
            ("P", "išsaugoti"), ("R", "išvalyti"), ("1–3", "profilis"), ("M", "meniu"), ("Q", "išeiti")]
    widths = [int(font(10, True).getlength(k)) + 14 + 6 + int(font(11).getlength(l)) + 18 for k, l in keys]
    total = sum(widths) + 16
    x = (UI_W - total) // 2
    glass(ui, x, 686, x + total, 714, 14, 0.7, blur=8, shadow=False)
    x += 10
    for (k, lab), wdt in zip(keys, widths):
        kw = int(font(10, True).getlength(k)) + 14
        rrect(ui, x, 691, x + kw, 709, 6, (255, 255, 255))
        T.append((x + kw // 2, 692, k, 10, COL["text"], True, "c"))
        T.append((x + kw + 6, 692, lab, 11, COL["muted"], False, "l"))
        x += wdt
    draw_texts(ui, auto_text(ui, T))
    if UI["console"]:
        T2 = []
        draw_console(ui, T2, st)
        draw_texts(ui, auto_text(ui, T2))
    return ui


def auto_text(ui, T):
    """Tamsiame fone tekstas automatiškai tampa šviesus, šviesiame – tamsus."""
    out = []
    for x, y, t, size, color, bold, al in T:
        if color in (COL["text"], COL["muted"]):
            w = int(font(size, bold).getlength(t))
            xx = x - w // 2 if al == "c" else x - w if al == "r" else x
            reg = ui[max(0, y):y + size + 4, max(0, xx):xx + max(w, 4)]
            if reg.size and reg.mean() < 128:
                color = (246, 244, 242) if color == COL["text"] else (190, 186, 184)
        out.append((x, y, t, size, color, bold, al))
    return out


render_ui_dark = render_ui


def render_ui(view, st, mirrors):
    return render_ui_glass(view, st, mirrors) if THEME == "light" else render_ui_dark(view, st, mirrors)


# ---------------- Konsolė (kaip veikia programa) ----------------
UI = {"console": False, "simple": False}
BTN = {"menu": (24, 16, 60, 52), "toggle": (0, 0, 0, 0), "close": (0, 0, 0, 0)}
CON_X = 770


def _n(v, d=2):
    return f"{v:+.{d}f}".replace(".", ",").replace("-", "−")


def draw_console(ui, T, st):
    """Šoninė konsolė dešinėje: visi skaičiavimai (išsami versija) arba paprastas paaiškinimas."""
    x1, x2, yb = CON_X, UI_W - 12, 676
    # plaukiojantis stiklo skydelis suapvalintais kampais (kaip ir kiti blokai)
    glass(ui, x1, 10, x2, yb, 26, a=0.9, blur=20)
    T.append((x1 + 24, 26, "Kaip veikia programa", 19, COL["text"], True, "l"))
    T.append((x1 + 24, 52, "Paprasta versija" if UI["simple"] else "Išsami versija: visi skaičiavimai", 12, COL["muted"], False, "l"))
    # apvalus jungiklis (paprasta / išsami)
    tx, ty = x2 - 196, 28
    on = UI["simple"]
    rrect(ui, tx, ty, tx + 46, ty + 24, 12, COL["green"] if on else (215, 212, 210))
    cv2.circle(ui, (tx + (34 if on else 12), ty + 12), 9, (255, 255, 255), -1, cv2.LINE_AA)
    T.append((tx + 54, ty + 4, "Paprasta", 12, COL["text"], on, "l"))
    BTN["toggle"] = (tx - 4, ty - 4, tx + 120, ty + 28)
    # uždaryti (apvalus mygtukas)
    cxx, cyy = x2 - 32, 40
    cv2.circle(ui, (cxx, cyy), 14, (228, 225, 223), -1, cv2.LINE_AA)
    cv2.line(ui, (cxx - 5, cyy - 5), (cxx + 5, cyy + 5), COL["muted"], 2, cv2.LINE_AA)
    cv2.line(ui, (cxx - 5, cyy + 5), (cxx + 5, cyy - 5), COL["muted"], 2, cv2.LINE_AA)
    BTN["close"] = (cxx - 16, cyy - 16, cxx + 16, cyy + 16)
    cv2.line(ui, (x1 + 20, 78), (x2 - 20, 78), COL["border"], 1)
    D = st.get("dbg") or {}
    y = 90

    def head(title, num):
        nonlocal y
        cv2.circle(ui, (x1 + 34, y + 9), 11, COL["accent"], -1, cv2.LINE_AA)
        T.append((x1 + 34, y + 1, str(num), 12, (255, 255, 255) if THEME == "light" else (25, 22, 20), True, "c"))
        T.append((x1 + 54, y, title, 14, COL["text"], True, "l"))
        y += 24

    def row(label, value, color=None):
        nonlocal y
        T.append((x1 + 54, y, label, 12, COL["muted"], False, "l"))
        T.append((x2 - 28, y, value, 12, color or COL["text"], False, "r"))
        y += 18

    COLS = [x2 - 28 - 60 * i for i in (3, 2, 1, 0)]

    def cols_head():
        nonlocal y
        for cx, nm in zip(COLS, ("K↔", "K↕", "D↔", "D↕")):
            T.append((cx, y, nm, 11, COL["accent"], True, "r"))
        y += 16

    def row4(label, vals, color=None):
        nonlocal y
        T.append((x1 + 54, y, label, 12, COL["muted"], False, "l"))
        for cx, v in zip(COLS, vals):
            T.append((cx, y, _n(v), 12, color or COL["text"], False, "r"))
        y += 18

    def line(text, color=None, size=13):
        nonlocal y
        T.append((x1 + 54, y, text, size, color or COL["text"], False, "l"))
        y += 20

    if not D:
        head("Laukiama duomenų", "…")
        line("Atsisėskite prieš kamerą ir paspauskite C.", COL["muted"])
        return
    if UI["simple"]:
        head("Kamera mato jus", 1)
        line(f"Rastos jūsų akys, kakta ir smakras.")
        line(f"Sėdite apie {D['dist_cm']:.0f} cm nuo kameros.", COL["muted"])
        y += 8
        head("Apskaičiuojama, kur jūsų akys", 2)
        ex, ey, ez = D["eye_cm"]
        line("Palyginti su įprasta padėtimi:", None, 12)
        line(f"{abs(ex):.0f} cm {'arčiau' if ex > 0 else 'toliau'}, "
             f"{abs(ey):.0f} cm {'kairiau' if ey > 0 else 'dešiniau'}, {abs(ez):.0f} cm {'aukščiau' if ez > 0 else 'žemiau'}.", COL["muted"], 12)
        y += 8
        head("Apskaičiuojami veidrodėlių kampai", 3)
        line("Pagal atspindžio dėsnį: veidrodėlis turi „žiūrėti“", COL["muted"], 12)
        line("per vidurį tarp jūsų akių ir kelio už automobilio.", COL["muted"], 12)
        line("DI šiek tiek pataiso, kur fizika suklysta.", COL["muted"], 12)
        y += 8
        head("Pridedami jūsų pageidavimai", 4)
        line(f"Profilis {st['profile']}: {'dar nėra pataisymų' if st['corrections'] == 0 else str(st['corrections']) + ' pataisymai'}.", COL["muted"], 12)
        y += 8
        head("Sprendimas", 5)
        if st["target"] is None:
            line("Dar renkami vaizdai…", COL["muted"])
        else:
            dmax = D["diff_max"]
            if dmax > TOL:
                line(f"Reikia pasukti iki {dmax:.1f}".replace(".", ",") + "°.", COL["amber"])
                line("Patvirtinkite mygtuku ENTER – tik tada veidrodėliai pajudės.", COL["muted"], 12)
            else:
                line("Veidrodėliai jau nustatyti gerai.", COL["green"])
        y += 8
        head("Greitis", 6)
        line(f"Vienas vaizdas apdorojamas per {st['ms']:.0f} ms.", COL["muted"], 12)
        return
    # ---- išsami versija ----
    head("Veido taškai (MediaPipe)", 1)
    for nm, (px, py) in zip(("Kairė akis", "Dešinė akis", "Kakta", "Smakras"), D["points"]):
        row(nm, f"x {px:6.0f}  y {py:6.0f} px")
    if st["pose"] is not None:
        row("Galva: posūkis / polinkis / pakrypimas", f"{_n(st['pose'][0],1)}° / {_n(st['pose'][1],1)}° / {_n(st['pose'][2],1)}°")
    y += 4
    head("Požymiai modeliui (po kalibravimo)", 2)
    for k in ("u_n", "v_n", "ipd_n", "face_w_n", "face_h_n"):
        row(k, _n(D["feat"][k], 4))
    y += 4
    head("Fizikinis skaičiavimas", 3)
    ex, ey, ez = D["eye_cm"]
    row("Akių padėtis x / y / z", f"{_n(ex,1)} / {_n(ey,1)} / {_n(ez,1)} cm")
    row("Atstumas iki kameros", f"{D['dist_cm']:.1f} cm".replace(".", ","))
    cols_head()
    row4("Kampai (fizika), °", D["phys"])
    y += 4
    head("DI pataisa (Ridge) ir profilis", 4)
    cols_head()
    row4("DI pataisa", D["corr"])
    row4(f"Profilio poslinkis (n = {st['corrections']})", D["offset"])
    row4("Šio vaizdo prognozė", D["pred"])
    y += 4
    head("10 vaizdų mediana → tikslas", 5)
    if st["target"] is not None:
        row4("Tikslas, °", st["target"], COL["amber"])
        row("Didžiausias skirtumas / riba", f"{D['diff_max']:.2f}° / {TOL:.2f}°".replace(".", ","),
            COL["amber"] if D["diff_max"] > TOL else COL["green"])
    else:
        row("Renkami vaizdai", f"{D['hist_len']} / {WINDOW}")
    y += 4
    head("Sauga ir greitis", 6)
    row("Automobilis", "stovi – leidžiama" if st["stopped"] else "važiuoja – blokuojama",
        COL["green"] if st["stopped"] else COL["red"])
    row("Vaizdas įrašomas?", "ne (tik 8 skaičiai)")
    row("Apdorojimo laikas", f"{st['ms']:.1f} ms".replace(".", ","))


def window_closed(name):
    """True, kai langas uždarytas paspaudus X (kitaip OpenCV jį atidarytų iš naujo)."""
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    inside = lambda b: b[0] <= x <= b[2] and b[1] <= y <= b[3]
    if inside(BTN["menu"]):
        UI["console"] = not UI["console"]
    elif UI["console"] and inside(BTN["close"]):
        UI["console"] = False
    elif UI["console"] and inside(BTN["toggle"]):
        UI["simple"] = not UI["simple"]


def main():
    model = load_model()
    det = make_detector()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    ok, frame = cap.read()
    if not ok:
        print("Kamera nerasta. Pakeiskite CAMERA_INDEX faile demo_camera.py.")
        msg = np.full((200, 640, 3), COL["bg"], np.uint8)
        draw_texts(msg, [(320, 60, "Kamera nerasta", 24, COL["amber"], True, "c"),
                         (320, 110, "Prijunkite kamerą arba uždarykite kitas ją naudojančias programas.", 14, COL["text"], False, "c"),
                         (320, 150, "Paspauskite bet kurį klavišą, kad uždarytumėte.", 12, COL["muted"], False, "c")])
        cv2.imshow("Išmanusis veidrodėlių reguliavimas", msg)
        while cv2.waitKey(100) == -1 and not window_closed("Išmanusis veidrodėlių reguliavimas"):
            pass
        cv2.destroyAllWindows()
        return
    h, w = frame.shape[:2]
    f_px = (w / 2) / math.tan(math.radians(WEBCAM_FOV_DEG / 2))
    calib, mirrors, profiles = Calibration(), Mirrors(), load_profiles()
    active, stopped, manual = "1", True, np.zeros(4)
    hist, raw_hist, times = deque(maxlen=WINDOW), deque(maxlen=WINDOW), deque(maxlen=30)
    last, msg, msg_t = time.time(), "", 0
    WIN = "Išmanusis veidrodėlių reguliavimas"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, UI_W, UI_H)
    cv2.setMouseCallback(WIN, on_mouse)
    print(f"Detektorius: {det.name}. Atsisėskite ~60 cm nuo kameros ir paspauskite C.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        dt, last = now - last, now
        t0 = time.perf_counter()
        d = det.detect(frame)
        proposal, pose, points, dbg = None, None, [], None
        view = cv2.flip(frame, 1)
        if d is None:
            hist.clear()
        else:
            f = raw_features(d, f_px, w, h)
            raw_hist.append(f)
            points = [(w - p[0], p[1]) for p in list(d["eyes"]) + [d["forehead"], d["chin"]]]
            pose = d["pose"]
            if calib.ref is not None:
                X = build_features(pd.DataFrame([calib.apply(f)]))
                pred = model.predict(X)[0]
                hist.append(pred)
                phys = X[GEO_PHYS].to_numpy()[0]
                dbg = {"points": points, "feat": X.iloc[0].to_dict(), "eye_cm": eye_physics(X)[0] * 100,
                       "dist_cm": 6.3 / f["ipd_n"], "phys": phys, "corr": pred - phys, "pred": pred,
                       "offset": profiles[active].offset, "hist_len": len(hist)}
                times.append((time.perf_counter() - t0) * 1000)
                if len(hist) == WINDOW:
                    proposal = profiles[active].apply(np.median(np.array(hist), axis=0))
        mirrors.step(dt)
        target = None if proposal is None else proposal + manual
        if dbg is not None:
            dbg["diff_max"] = float(np.abs(target - mirrors.angle).max()) if target is not None else 0.0
        # būsena
        progress = None
        if d is None:
            title, sub, color, ic = "Veidas nerastas", "Atsisėskite prieš kamerą", COL["gray"], "dot"
        elif calib.ref is None:
            title, sub, color, ic = "Reikia kalibruoti", "Sėdėkite ~60 cm nuo kameros ir spauskite C", COL["blue"], "calib"
        elif target is None:
            title, sub, color, ic = "Analizuojama…", "Renkami vaizdai", COL["blue"], "busy"
            progress = len(hist) / WINDOW
        else:
            diff = np.abs(target - mirrors.angle).max()
            if mirrors.moving:
                title, sub, color, ic = "Reguliuojama…", "Varikliai suka veidrodėlius", COL["blue"], "busy"
            elif diff > TOL and stopped:
                title, sub, color, ic = "Siūloma nauja padėtis", f"Skirtumas {diff:.1f}°  ·  ENTER – patvirtinti".replace(".", ","), COL["amber"], "warn"
            elif diff > TOL:
                title, sub, color, ic = "Važiuojant nereguliuojama", "Sustokite, kad galėtumėte reguliuoti", COL["red"], "stop"
            else:
                title, sub, color, ic = "Veidrodėliai nustatyti", "Padėtis tinka jūsų sėdėjimo padėčiai", COL["green"], "ok"
        st = {"detector": det.name.split(" (")[0], "ms": float(np.mean(times)) if times else 0, "profile": active,
              "corrections": profiles[active].n, "stopped": stopped, "points": points, "pose": pose,
              "toast": msg if now - msg_t < 2.5 else "", "title": title, "sub": sub, "color": color, "target": target,
              "icon": ic, "progress": progress, "dbg": dbg}
        cv2.imshow(WIN, render_ui(view, st, mirrors))

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27) or window_closed(WIN):
            break
        if k == ord("m"):
            UI["console"] = not UI["console"]
        if k == ord("n"):
            UI["simple"] = not UI["simple"]
        if k == ord("c") and len(raw_hist) >= 5:
            calib.set({c: float(np.median([r[c] for r in raw_hist])) for c in FEATURES})
            hist.clear()
            manual = np.zeros(4)                      # neišsaugoti rankiniai pataisymai pamirštami
            msg, msg_t = "Kalibruota", now
        if k == ord("r"):                             # ištrinti profilio išsaugotus pataisymus
            profiles[active] = DriverProfile()
            save_profiles(profiles)
            manual = np.zeros(4)
            msg, msg_t = f"Profilis {active} išvalytas", now
        if k in (ord("1"), ord("2"), ord("3")):
            active, manual = chr(k), np.zeros(4)
            msg, msg_t = f"Pasirinktas profilis {active}", now
        if k == ord("v"):
            stopped = not stopped
            if not stopped:
                mirrors.moving = False
        if k == 13 and target is not None and stopped:              # ENTER - žmogaus patvirtinimas
            mirrors.target, mirrors.moving = target, True
        step = {ord("w"): (1, 0.2), ord("s"): (1, -0.2), ord("a"): (0, 0.2), ord("d"): (0, -0.2),
                ord("i"): (3, 0.2), ord("k"): (3, -0.2), ord("j"): (2, 0.2), ord("l"): (2, -0.2)}
        if k in step and stopped:
            i, v = step[k]
            manual[i] += v
            mirrors.angle[i] += v
            mirrors.target = mirrors.angle.copy()
        if k == ord("p") and proposal is not None:
            profiles[active].add_correction(proposal + manual, proposal - profiles[active].offset)
            save_profiles(profiles)
            manual = np.zeros(4)
            msg, msg_t = f"Pataisymas išsaugotas profilyje {active}", now
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except Exception:                    # be konsolės klaida kitaip nesimatytų
        import traceback
        (ROOT / "klaida.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
