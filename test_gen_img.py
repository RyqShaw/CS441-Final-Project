import cv2, numpy as np, os, json

# ---------------- settings ----------------
PAGE       = "page.jpg"
N_EQ       = 33
PAD        = 15          # margin around each equation (px, full-res)
LINE_LEN   = 60          # min horizontal run to count as a ruled line (px)
THICK      = 4           # strokes at least this tall are treated as ink (bars, pen)
INK_THRESH = None        # None = Otsu; or set e.g. 0.65 to force a stricter ink cutoff (0-1)
ROI_FILE   = "rois.json" # boxes are cached here so you only draw them once
# ------------------------------------------

img = cv2.imread(PAGE, cv2.IMREAD_GRAYSCALE)
H, W = img.shape

# 1. flatten lighting
bg   = cv2.medianBlur(img, 51)
norm = cv2.divide(img, bg, scale=255)

# 2. ink mask
if INK_THRESH is None:
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
else:
    _, bw = cv2.threshold(norm, int(INK_THRESH * 255), 255, cv2.THRESH_BINARY_INV)
bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # kill speckle

# 3. find thin horizontal ruled lines (long + thin), leave thick bars/strokes alone
long_h  = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_LEN, 1)))
thick_h = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_LEN, THICK)))
thick_h = cv2.dilate(thick_h, np.ones((5, 5), np.uint8))   # protect neighbourhood of bars
lines   = cv2.bitwise_and(long_h, cv2.bitwise_not(thick_h))
lines   = cv2.dilate(lines, np.ones((3, 1), np.uint8))      # cover line edges

# 4. remove lines, then repair small gaps where handwriting crossed a line
clean = cv2.bitwise_and(bw, cv2.bitwise_not(lines))
clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

# 5. drop tiny leftover specks (connected components smaller than a few px)
n, lab, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
for i in range(1, n):
    if stats[i, cv2.CC_STAT_AREA] < 12:
        clean[lab == i] = 0

# 6. output page: ink keeps its grayscale value, everything else white
page_clean = np.full_like(norm, 255)
page_clean[clean > 0] = norm[clean > 0]
cv2.imwrite("page_clean.png", page_clean)   # CHECK THIS before cropping

# ---------------- select boxes ----------------
scale = min(1.0, 950 / H)
if os.path.exists(ROI_FILE):
    rois = json.load(open(ROI_FILE))
    print(f"Loaded {len(rois)} cached boxes from {ROI_FILE} (delete it to redraw)")
else:
    rois = []

view = cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), None, fx=scale, fy=scale)
while len(rois) < N_EQ:
    n_next = len(rois) + 1
    disp = view.copy()
    for k, (x, y, w, h) in enumerate(rois, 1):           # show finished boxes
        cv2.rectangle(disp, (int(x*scale), int(y*scale)),
                      (int((x+w)*scale), int((y+h)*scale)), (0, 160, 0), 1)
        cv2.putText(disp, str(k), (int(x*scale), int(y*scale) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 160, 0), 1)
    cv2.putText(disp, f"Draw equation {n_next}/{N_EQ}  ENTER=accept  c=redo  ESC=save&quit",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    x, y, w, h = cv2.selectROI("select", disp, showCrosshair=False)
    if w == 0 or h == 0:
        k = cv2.waitKey(0) & 0xFF
        if k == 27:
            break
        continue
    rois.append([int(x/scale), int(y/scale), int(w/scale), int(h/scale)])
    json.dump(rois, open(ROI_FILE, "w"))                  # save progress each time
cv2.destroyAllWindows()

# ---------------- write crops ----------------
os.makedirs("crops_raw", exist_ok=True)
os.makedirs("crops_clean", exist_ok=True)
for n, (x, y, w, h) in enumerate(rois, 1):
    x0, y0 = max(0, x - PAD), max(0, y - PAD)
    x1, y1 = min(W, x + w + PAD), min(H, y + h + PAD)
    cv2.imwrite(f"crops_raw/eq_{n:03d}.png",   img[y0:y1, x0:x1])
    cv2.imwrite(f"crops_clean/eq_{n:03d}.png", page_clean[y0:y1, x0:x1])
print(f"Wrote {len(rois)} crops to crops_raw/ and crops_clean/")

# ---------------- manifest (optional) ----------------
if os.path.exists("labels.txt"):
    with open("manifest.jsonl", "w", encoding="utf-8") as f:
        for line in open("labels.txt", encoding="utf-8"):
            if " | " not in line:
                continue
            num, latex = line.strip().split(" | ", 1)
            fn = f"eq_{int(num):03d}.png"
            if os.path.exists(f"crops_clean/{fn}"):
                f.write(json.dumps({"filename": fn, "latex": latex}) + "\n")
    print("Wrote manifest.jsonl")
