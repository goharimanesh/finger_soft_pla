"""
Download the JavaScript libraries and the MediaPipe model next to the dashboard, so that it works without
internet access (or where a CDN is filtered). Run once on a computer with internet:
    python dashboard/vendor/fetch_libs.py
The dashboard always tries ./vendor/ first and falls back to the CDN.
"""
import os, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
MP = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14"
FILES = {
    "three.module.min.js": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js",
    "plotly.min.js": "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js",
    "tasks-vision/vision_bundle.mjs": MP + "/vision_bundle.mjs",
    "tasks-vision/wasm/vision_wasm_internal.js": MP + "/wasm/vision_wasm_internal.js",
    "tasks-vision/wasm/vision_wasm_internal.wasm": MP + "/wasm/vision_wasm_internal.wasm",
    "tasks-vision/wasm/vision_wasm_nosimd_internal.js": MP + "/wasm/vision_wasm_nosimd_internal.js",
    "tasks-vision/wasm/vision_wasm_nosimd_internal.wasm": MP + "/wasm/vision_wasm_nosimd_internal.wasm",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
}
for rel, url in FILES.items():
    dst = os.path.join(HERE, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print("ok  ", rel); continue
    print("get ", rel, "<-", url)
    urllib.request.urlretrieve(url, dst)
print("done - restart the dashboard")
