import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import numpy as np
import cv2

# ===================== Global =====================
original_pil = None
display_size = (360, 360)

# ===================== Helpers =====================
def resize_for_display(pil_img, size=display_size):
    ow, oh = pil_img.size
    mw, mh = size
    scale = min(mw / ow, mh / oh)
    nw, nh = int(ow * scale), int(oh * scale)

    resized = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (32, 32, 32))
    canvas.paste(resized, ((mw - nw)//2, (mh - nh)//2))
    return canvas

def show_image(img, canvas):
    disp = resize_for_display(img)
    tk_img = ImageTk.PhotoImage(disp)
    canvas.image = tk_img
    canvas.delete("all")
    canvas.create_image(180, 180, image=tk_img)

# ===================== Filters =====================
def grayscale(img):
    g = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    return Image.fromarray(g).convert("RGB")

def gaussian(img, k=3):
    k = max(1, k*2+1)
    return Image.fromarray(cv2.GaussianBlur(np.array(img), (k, k), 0))

def median(img, k=3):
    return Image.fromarray(cv2.medianBlur(np.array(img), k))

def mean(img, k=3):
    return Image.fromarray(cv2.blur(np.array(img), (k, k)))

def min_filter(img, k=3):
    return Image.fromarray(cv2.erode(np.array(img), np.ones((k, k), np.uint8)))

def max_filter(img, k=3):
    return Image.fromarray(cv2.dilate(np.array(img), np.ones((k, k), np.uint8)))

def threshold(img):
    g = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    _, t = cv2.threshold(g, 128, 255, cv2.THRESH_BINARY)
    return Image.fromarray(t).convert("RGB")

def canny(img):
    g = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    return Image.fromarray(cv2.Canny(g, 100, 200)).convert("RGB")

def sharpen(img):
    k = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return Image.fromarray(cv2.filter2D(np.array(img), -1, k))

def hist_eq(img):
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb[:,:,0] = cv2.equalizeHist(ycrcb[:,:,0])
    res = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    return Image.fromarray(res)

# ===================== Noise =====================
def gaussian_noise(img):
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, 40, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

def salt_pepper(img):
    arr = np.array(img)
    out = arr.copy()
    n = int(0.04 * arr.size / 3)
    coords = [np.random.randint(0, i-1, n) for i in arr.shape[:2]]
    out[coords[0], coords[1]] = 255
    coords = [np.random.randint(0, i-1, n) for i in arr.shape[:2]]
    out[coords[0], coords[1]] = 0
    return Image.fromarray(out)

# ===================== Dictionaries =====================
filters = {
    "Grayscale": grayscale,
    "Gaussian Blur": gaussian,
    "Median Filter": median,
    "Mean Filter": mean,
    "Min Filter": min_filter,
    "Max Filter": max_filter,
    "Threshold": threshold,
    "Canny Edge Detection": canny,
    "Sharpen": sharpen,
    "Histogram Equalization": hist_eq
}

noises = {
    "Gaussian Noise": gaussian_noise,
    "Salt & Pepper Noise": salt_pepper
}

# ===================== Actions =====================
def open_image():
    global original_pil
    path = filedialog.askopenfilename(
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp")]
    )
    if not path:
        return
    original_pil = Image.open(path).convert("RGB")
    show_image(original_pil, canvas_original)
    canvas_result.delete("all")
    status.set("Original image loaded")

def apply_filter():
    if not original_pil:
        return
    f = filter_box.get()
    if f in filters:
        if f in ["Gaussian Blur", "Median Filter", "Mean Filter", "Min Filter", "Max Filter"]:
            img = filters[f](original_pil, param.get())
        else:
            img = filters[f](original_pil)
        show_image(img, canvas_result)
        status.set(f"Filter applied: {f}")

def apply_noise():
    if not original_pil:
        return
    n = noise_box.get()
    if n in noises:
        img = noises[n](original_pil)
        show_image(img, canvas_result)
        status.set(f"Noise added: {n}")

def save_image():
    if not hasattr(canvas_result, "image"):
        return
    path = filedialog.asksaveasfilename(defaultextension=".png")
    if path:
        canvas_result.image._PhotoImage__photo.write(path)
        status.set("Processed image saved")

# ===================== GUI =====================
root = tk.Tk()
root.title("Professional Image Processing App")
root.geometry("1200x760")
root.configure(bg="#1e1e1e")
root.resizable(False, False)

style = ttk.Style()
style.theme_use("clam")

# --------- Global Style ----------
style.configure(".", background="#1e1e1e", foreground="white", font=("Segoe UI", 10))
style.configure("TButton", padding=6)

# -Combobox Black Style
style.configure(
    "Black.TCombobox",
    fieldbackground="#000000",
    background="#000000",
    foreground="white",
    arrowcolor="white"
)
style.map(
    "Black.TCombobox",
    fieldbackground=[("readonly", "#000000")],
    foreground=[("readonly", "white")],
    background=[("readonly", "#000000")]
)

# ---------- Sidebar ----------
sidebar = ttk.Frame(root, width=270)
sidebar.pack(side="left", fill="y", padx=15, pady=15)

ttk.Label(sidebar, text="Controls", font=("Segoe UI", 15, "bold")).pack(pady=(5, 15))

ttk.Button(sidebar, text="📂 Open Image", command=open_image).pack(fill="x", pady=6)

ttk.Label(sidebar, text="Filters").pack(anchor="w", pady=(12, 2))
filter_box = ttk.Combobox(
    sidebar,
    values=list(filters.keys()),
    state="readonly",
    style="Black.TCombobox"
)
filter_box.set("Select Filter")
filter_box.pack(fill="x", pady=4)

ttk.Label(sidebar, text="Kernel Size").pack(anchor="w")
param = tk.IntVar(value=3)
ttk.Scale(sidebar, from_=1, to=9, orient="horizontal", variable=param).pack(fill="x")

ttk.Button(sidebar, text="🎨 Apply Filter", command=apply_filter).pack(fill="x", pady=6)

ttk.Label(sidebar, text="Noise").pack(anchor="w", pady=(15, 2))
noise_box = ttk.Combobox(
    sidebar,
    values=list(noises.keys()),
    state="readonly",
    style="Black.TCombobox"
)
noise_box.set("Select Noise")
noise_box.pack(fill="x", pady=4)

ttk.Button(sidebar, text="✨ Apply Noise", command=apply_noise).pack(fill="x", pady=6)

ttk.Separator(sidebar).pack(fill="x", pady=18)
ttk.Button(sidebar, text="💾 Save Result", command=save_image).pack(fill="x")

# ---------- Main Area ----------
main = ttk.Frame(root)
main.pack(side="right", expand=True, fill="both", padx=10, pady=10)

preview = ttk.Frame(main)
preview.pack(expand=True)

ttk.Label(preview, text="Original Image", font=("Segoe UI", 12, "bold")).grid(row=0, column=0, pady=(0, 8))
canvas_original = tk.Canvas(preview, width=360, height=360, bg="#202020", highlightthickness=0)
canvas_original.grid(row=1, column=0, padx=40)

ttk.Label(preview, text="Processed Image", font=("Segoe UI", 12, "bold")).grid(row=0, column=1, pady=(0, 8))
canvas_result = tk.Canvas(preview, width=360, height=360, bg="#202020", highlightthickness=0)
canvas_result.grid(row=1, column=1, padx=40)

# ---------- Status Bar ----------
status = tk.StringVar(value="Ready")
ttk.Label(root, textvariable=status, relief="sunken", anchor="w").pack(side="bottom", fill="x")

root.mainloop()