## Module 02 — Color Spaces

A **colour space** is a mathematical model that describes colours as tuples
of numbers.  OpenCV ships conversions between 200+ colour space pairs via
`cv2.cvtColor(image, cv2.COLOR_<SRC>2<DST>)`.

### Common Colour Spaces

| Space | Channels | Best used for |
|-------|----------|---------------|
| **BGR** | Blue, Green, Red | OpenCV default — all I/O |
| **RGB** | Red, Green, Blue | matplotlib, Pillow, TensorFlow |
| **Grayscale** | Intensity | Edge detection, thresholding |
| **HSV** | Hue, Saturation, Value | Colour-based masking, tracking |
| **LAB** | Lightness, a*, b* | Perceptual colour comparison |
| **YCrCb** | Luma, Chroma-Red, Chroma-Blue | Skin detection, JPEG compression |

### Why HSV for Masking?

In BGR a "green" pixel can be `(0,200,0)` or `(30,255,30)` — the green
component is entangled with brightness.  In HSV, hue is a single channel
(0–180 in OpenCV), so you set one numeric range regardless of lighting.

```python
hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
lower = np.array([40, 50, 50])    # green range
upper = np.array([80, 255, 255])
mask  = cv2.inRange(hsv, lower, upper)
result = cv2.bitwise_and(frame, frame, mask=mask)
```

### Files

| File | Description |
|------|-------------|
| `color_spaces.py` | Convert portrait to 5 colour spaces, HSV skin mask, green block isolator |

### Running

```bash
python3 color_spaces.py
```

### Output Images

| File | What it shows |
|------|---------------|
| `output/gray.png` | Grayscale conversion |
| `output/hsv.png` | HSV representation (H=hue wheel, S=saturation, V=brightness) |
| `output/lab.png` | LAB conversion — L channel = perceptual lightness |
| `output/ycrcb.png` | YCrCb — useful for skin detection |
| `output/skin_mask.png` | Binary mask: white = skin-range pixels |
| `output/skin_masked.png` | Original pixels kept only where mask is white |
| `output/green_mask.png` | Isolated green block from colour-blocks image |
| `output/hsv_channels.png` | H, S, V channels side by side |

### References

* [Changing Colorspaces](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html)
* [HSV color picker](https://colorpicker.me/)
