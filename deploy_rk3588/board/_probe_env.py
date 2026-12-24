import sys
print("py", sys.version)
for name in ("numpy", "PIL", "cv2"):
    try:
        mod = __import__(name)
        print(name, getattr(mod, "__version__", "ok"))
    except Exception as e:
        print(name, "MISSING", type(e).__name__)
