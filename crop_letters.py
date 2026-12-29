"""CENG 463 Hackathon II: cut the letters out of a photo of the handwriting sheet.

Usage (Colab or local Python, needs opencv-python, numpy, pillow):

    from crop_letters import crop_photo
    crop_photo("my_photo.jpg", out_dir="TeamName", person="p03", page=1)

writes one grayscale PNG (64 x 64, dark ink on light paper) per filled box:

    TeamName/p03/g_breve/p03_page1_box04.png

and TeamName/p03/p03_page1_check.png, an overview. LOOK AT IT before you upload:
green = saved, red = treated as empty.

iPhone .heic photos: run  pip install pillow-heif  first, or send the photo as JPEG.
"""
import itertools
import os

import cv2
import numpy as np
from PIL import Image

# Row order on the sheet: (folder name, letter). Folder names are plain ASCII on purpose.
ROWS = [("c", "c"), ("c_cedilla", "ç"), ("g", "g"), ("g_breve", "ğ"),
        ("i_dotless", "ı"), ("i", "i"), ("o", "o"), ("o_umlaut", "ö"),
        ("s", "s"), ("s_cedilla", "ş"), ("u", "u"), ("u_umlaut", "ü")]
N_COLS = 10

# Sheet geometry in millimetres (A4, origin = top left corner)
PAGE_W, PAGE_H = 210, 297
MARKER = 16
MARKER_POS = {0: (10, 10), 1: (184, 10), 2: (184, 271), 3: (10, 271)}   # id: top left corner
BOX = 15
X0, Y0 = 30, 38
STEP_X, STEP_Y = 15.8, 18.8

PX = 10          # pixels per mm in the straightened sheet
INSET = 1.0      # mm cut off on each side, so that the printed frame is not in the crop
OUT_SIZE = 64


def load_gray(path):
    """Read a photo as a grayscale array (also works with non-ASCII paths and HEIC)."""
    if str(path).lower().endswith((".heic", ".heif")):
        try:
            import pillow_heif
        except ImportError:
            raise SystemExit("HEIC photo: run  !pip install pillow-heif  in a cell first, or use a JPEG.")
        pillow_heif.register_heif_opener()
    return np.array(Image.open(path).convert("L"))


def find_markers(gray):
    """Find the corner markers. Several image sizes are tried: in a very large photo, white specks
    of a bad printer spoil the markers; in a small one, they disappear."""
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
    longest = max(gray.shape)
    for size in (2000, 1400, 2800, 1000, longest):
        k = min(size / longest, 1)
        small = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else gray
        corners, ids, _ = detector.detectMarkers(small)
        found = {i: [] for i in MARKER_POS}
        for i, pts in zip([] if ids is None else np.ravel(ids), corners):
            if int(i) in found:
                found[int(i)].append((pts.reshape(4, 2) + 0.5) / k - 0.5)
        yield found


def fit_sheet(found):
    """Another sheet may be in the photo too: take the four markers that fit together, largest sheet first.

    Returns the photo -> sheet transformation, or None."""
    order = sorted(MARKER_POS)
    dst = np.float32([p for i in order for x, y in [MARKER_POS[i]]
                      for p in ((x, y), (x + MARKER, y), (x + MARKER, y + MARKER), (x, y + MARKER))]) * PX
    best, best_area = None, 0
    for four in itertools.product(*(found[i] for i in order)):
        src = np.float32(np.concatenate(four))
        H, _ = cv2.findHomography(src, dst)
        if H is None:
            continue
        error = np.abs(cv2.perspectiveTransform(src[None], H)[0] - dst).max()
        area = cv2.contourArea(np.float32([m.mean(axis=0) for m in four]))
        if error <= 4 * PX and area > best_area:
            best, best_area = H, area
    return best


def straighten(gray):
    """Find the four corner markers and return the sheet seen exactly from above."""
    seen = set()
    for found in find_markers(gray):
        H = fit_sheet(found)
        if H is not None:
            return cv2.warpPerspective(gray, H, (PAGE_W * PX, PAGE_H * PX), flags=cv2.INTER_AREA,
                                       borderValue=255)
        seen |= {i for i in found if found[i]}
    missing = [n for i, n in enumerate(("top left", "top right", "bottom right", "bottom left")) if i not in seen]
    raise ValueError(f"Corner marker(s) not found: {', '.join(missing) or 'not all from the same sheet'}. "
                     "Take the photo again: whole sheet visible, sharp, no strong shadow.")


def even_light(sheet):
    """Divide by the local paper brightness: removes shadows, paper becomes about 255."""
    small = cv2.resize(sheet, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    paper = cv2.medianBlur(cv2.dilate(small, np.ones((9, 9), np.uint8)), 31)
    paper = cv2.resize(paper, (sheet.shape[1], sheet.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(sheet.astype(np.float32) / np.maximum(paper, 1) * 255, 0, 255).astype(np.uint8)


def frame_offset(sheet, x, y, reach):
    """Look for the printed frame near its expected place (paper is never perfectly flat).

    x, y: expected top left corner in mm, reach: how far to look in mm. Returns the (dx, dy)
    correction in pixels, or nan if no frame is visible. All four sides must be there, so that
    a pen stroke is not easily mistaken for the frame."""
    b, m = round(BOX * PX), round(reach * PX)
    x, y = round(x * PX), round(y * PX)
    around = sheet[y - m:y + b + m + 1, x - m:x + b + m + 1]
    dark = cv2.GaussianBlur(np.minimum(255 - around, 90).astype(np.float32), (0, 0), 2)
    n = 2 * m + 1
    row = np.cumsum(np.pad(dark, ((0, 0), (1, 0))), axis=1)        # running sums along rows / columns
    col = np.cumsum(np.pad(dark, ((1, 0), (0, 0))), axis=0)
    horizontal = (row[:, b + 1:] - row[:, :-b - 1]) / (b + 1)      # mean darkness of a horizontal side
    vertical = (col[b + 1:, :] - col[:-b - 1, :]) / (b + 1)
    sides = [horizontal[:n, :n], horizontal[b:b + n, :n], vertical[:n, :n], vertical[:n, b:b + n]]
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
    score = np.min(sides, axis=0) - 0.05 * np.hypot(xx, yy)        # prefer small corrections
    dy, dx = np.unravel_index(np.argmax(score), score.shape)
    return (dx - m, dy - m) if score[dy, dx] > 4 else (np.nan, np.nan)


def smooth_offsets(off, tolerance=8):
    """Fit one smooth bend to all corrections (RANSAC), ignoring boxes that jumped somewhere else.

    Needed when the printer leaves the frames almost invisible. Returns None if nothing fits."""
    r, c = np.mgrid[0:len(ROWS), 0:N_COLS]
    r, c = r.ravel() / (len(ROWS) - 1) - 0.5, c.ravel() / (N_COLS - 1) - 0.5
    A = np.stack([np.ones_like(r), r, c, r * c, r * r, c * c], axis=1)
    flat = off.reshape(-1, 2)
    seen = np.where(~np.isnan(flat[:, 0]))[0]
    if len(seen) < 20:
        return None
    rng, best = np.random.default_rng(0), np.zeros(len(seen), bool)
    for _ in range(1500):
        pick = rng.choice(seen, 6, replace=False)
        if np.linalg.cond(A[pick]) > 200:
            continue
        fit = A @ np.linalg.solve(A[pick], flat[pick])
        if np.abs(fit).max() > 70:                                 # more than 7 mm: not a sheet of paper
            continue
        good = np.hypot(*(fit[seen] - flat[seen]).T) < tolerance
        if good.sum() > best.sum():
            best = good
    if best.sum() < 20:
        return None
    use = seen[best]
    return (A @ np.linalg.lstsq(A[use], flat[use], rcond=None)[0]).reshape(off.shape)


def box_corners(sheet):
    """Top left corner (pixels) of every box: a smooth bend for the whole sheet, then a small local step."""
    def search(start, reach):
        return np.array([[frame_offset(sheet, X0 + c * STEP_X + start[r, c, 0] / PX,
                                       Y0 + r * STEP_Y + start[r, c, 1] / PX, reach)
                          for c in range(N_COLS)] for r in range(len(ROWS))], float)
    zero = np.zeros((len(ROWS), N_COLS, 2))
    bend = smooth_offsets(search(zero, 4.5))
    if bend is None:
        print("  Printed frames are faint, using the corner markers only. Fine if the overview picture looks right.")
        bend = zero
    fine = search(bend, 1.2)
    corners = {}
    for r in range(len(ROWS)):
        for c in range(N_COLS):
            near = fine[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].reshape(-1, 2)
            near = near[~np.isnan(near[:, 0])]
            step = np.median(near, axis=0) if len(near) >= 3 else np.zeros(2)
            dx, dy = bend[r, c] + step
            corners[r, c] = (round((X0 + c * STEP_X) * PX + dx), round((Y0 + r * STEP_Y) * PX + dy))
    return corners


def remove_frame(cell):
    """Paint over leftovers of the printed frame: thin dark pieces lying along the border."""
    h, w = cell.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats((cell < 200).astype(np.uint8), connectivity=8)
    edge = int(0.09 * w)
    out = cell.copy()
    for k in range(1, n):
        x, y, bw, bh, _ = stats[k]
        if x + bw <= edge or y + bh <= edge or x >= w - edge or y >= h - edge:
            mask = cv2.dilate((lab == k).astype(np.uint8), np.ones((5, 5), np.uint8))
            out[mask > 0] = 255
    return out


def is_empty(cell):
    """A box counts as empty if almost nothing in it is darker than the paper (thin, pale pens count too)."""
    return (cv2.GaussianBlur(cell, (0, 0), 1.5) < 212).mean() < 0.004


def ink_pieces(sheet, corners):
    """Find the pen strokes of the whole sheet and give each piece to the box with the nearest centre."""
    soft = cv2.GaussianBlur(sheet, (0, 0), 1.5)
    ink = (soft < 212).astype(np.uint8)
    band = np.zeros_like(ink)                                      # where the printed frames are
    for x, y in corners.values():
        cv2.rectangle(band, (x, y), (x + BOX * PX, y + BOX * PX), 1, 13)
    long = 4 * PX
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, long), np.uint8)) \
        | cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((long, 1), np.uint8))
    ink[(lines & band) > 0] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))    # reconnect cut strokes
    n, label, stats, centre = cv2.connectedComponentsWithStats(ink, connectivity=8)
    wide = cv2.dilate(band, np.ones((13, 13), np.uint8))
    pieces, sure = {key: [] for key in corners}, set()
    keys = list(corners)
    middle = np.array([corners[k] for k in keys]) + BOX * PX / 2
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        part = label[y:y + h, x:x + w] == k
        if area < 25 or max(w, h) > 1.2 * BOX * PX or soft[y:y + h, x:x + w][part].min() > 200:
            continue                                               # speck, shadow edge or printed line
        if band[y:y + h, x:x + w][part].mean() > 0.8:
            continue                                               # leftover of a frame
        away = np.abs(middle - centre[k])
        near = int(np.argmin(np.hypot(*away.T)))
        if away[near].max() < 0.5 * STEP_Y * PX:
            pieces[keys[near]].append(k)
            if area >= 200 or not wide[y:y + h, x:x + w][part].any():
                sure.add(k)                                        # certainly pen, not a bit of the frame
    return label, stats, pieces, sure


def follow_ink(sheet, window, label, stats, mine, sure):
    """If a letter sticks out of its box, move the window so that the whole letter is inside.

    Returns the new window and its cell, or None if the letter is inside the box anyway."""
    x1, y1, x2, y2 = window
    pen = [k for k in mine if k in sure]
    if not pen:
        return None
    left, top = stats[pen, 0].min(), stats[pen, 1].min()
    right, bottom = (stats[pen, 0] + stats[pen, 2]).max(), (stats[pen, 1] + stats[pen, 3]).max()
    if left >= x1 and top >= y1 and right <= x2 and bottom <= y2:
        return None
    def shift(lo, hi, a, b, pad=4):
        if hi - lo + 2 * pad > b - a:
            return round((lo + hi - a - b) / 2)
        return min(lo - pad - a, 0) + max(hi + pad - b, 0)
    dx, dy = int(shift(left, right, x1, x2)), int(shift(top, bottom, y1, y2))
    x1, x2, y1, y2 = x1 + dx, x2 + dx, y1 + dy, y2 + dy
    part = label[y1:y2, x1:x2]
    grow = np.ones((7, 7), np.uint8)
    own = cv2.dilate(np.isin(part, mine).astype(np.uint8), grow)
    cell = np.where(own > 0, sheet[y1:y2, x1:x2], 255).astype(np.uint8)        # neighbours and frame out
    return (x1, y1, x2, y2), cell


def crop_photo(path, out_dir, person, page=1):
    """Cut all filled boxes out of one photo. Returns the number of saved letters."""
    sheet = even_light(straighten(load_gray(path)))
    corners = box_corners(sheet)
    label, stats, pieces, sure = ink_pieces(sheet, corners)
    check = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
    base = os.path.join(out_dir, person)
    saved = 0
    for r, (name, _) in enumerate(ROWS):
        folder = os.path.join(base, name)
        os.makedirs(folder, exist_ok=True)
        for c in range(N_COLS):
            x, y = corners[r, c]
            inset, size = round(INSET * PX), round(BOX * PX)
            x1, y1, x2, y2 = x + inset, y + inset, x + size - inset, y + size - inset
            moved = follow_ink(sheet, (x1, y1, x2, y2), label, stats, pieces[r, c], sure)
            if moved:
                (x1, y1, x2, y2), cell = moved
            else:
                cell = remove_frame(sheet[y1:y2, x1:x2])
            empty = is_empty(cell)
            cv2.rectangle(check, (x1, y1), (x2, y2), (0, 0, 255) if empty else (0, 170, 0), 5)
            if empty:
                continue
            small = cv2.resize(cell, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
            Image.fromarray(small).save(os.path.join(folder, f"{person}_page{page}_box{c + 1:02d}.png"))
            saved += 1
    check = cv2.resize(check, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    Image.fromarray(check[:, :, ::-1]).save(os.path.join(base, f"{person}_page{page}_check.png"))
    print(f"{path}: {saved} letters saved, {len(ROWS) * N_COLS - saved} boxes empty")
    return saved
