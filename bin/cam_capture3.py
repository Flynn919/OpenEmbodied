import os, sys, time
import numpy as np, cv2
import pyorbbecsdk as ob

def log(*a): print(*a); sys.stdout.flush()

ctx = ob.Context()
dev = ctx.query_devices().get_device_by_index(0)
log("设备:", dev.get_device_info().get_name())

lid = getattr(ob.OBPropertyID, 'OB_PROP_LASER_BOOL', None)
if lid is not None:
    try:
        dev.set_bool_property(lid, True)
        log("激光: ", dev.get_bool_property(lid))
    except Exception as e:
        log("激光设置失败:", e)

pipe = ob.Pipeline(dev)
cfg = ob.Config()
want = [('depth', ob.OBSensorType.DEPTH_SENSOR),
        ('ir', ob.OBSensorType.IR_SENSOR),
        ('color', ob.OBSensorType.COLOR_SENSOR)]
WITH_IR = os.environ.get('NERO_WITH_IR', '0') == '1'
if not WITH_IR:
    want = [(k, st) for k, st in want if k != 'ir']
for k, st in want:
    try:
        prof = pipe.get_stream_profile_list(st).get_default_video_stream_profile()
        cfg.enable_stream(prof)
        log("启用 %-6s %dx%d @%d fmt=%s" % (k, prof.get_width(), prof.get_height(),
                                            prof.get_fps(), prof.get_format()))
    except Exception as e:
        log("跳过", k, str(e)[:50])

pipe.start(cfg)
grabbed = {k: None for k, _ in want}
counts = {k: 0 for k, _ in want}
t0 = time.time()
total = 0
while total < 40 and time.time() - t0 < 10:
    fs = pipe.wait_for_frames(1000)
    if fs is None:
        continue
    total += 1
    for k, getter in [('depth', 'get_depth_frame'), ('ir', 'get_ir_frame'), ('color', 'get_color_frame')]:
        try:
            f = getattr(fs, getter)()
            if f is not None:
                grabbed[k] = f
                counts[k] += 1
        except Exception:
            pass
dt = time.time() - t0
log("\n%.1fs 内 frameset=%d  → %.1f fps" % (dt, total, total/dt))
for k, c in counts.items():
    log("  %-6s 出现 %d 次 (%.1f fps)" % (k, c, c/dt))

def to_np16(f):
    return np.frombuffer(f.get_data(), dtype=np.uint16).reshape(f.get_height(), f.get_width())

out = {}
if grabbed['depth'] is not None:
    d = grabbed['depth']
    a = to_np16(d)
    s = d.get_depth_scale()
    v = a[a > 0]
    log("\n深度: %dx%d  scale=%s mm  有效=%.2f%%" % (d.get_width(), d.get_height(), s, 100.0*v.size/a.size))
    if v.size:
        log("  范围: min=%.0f 中位=%.0f max=%.0f mm" % (v.min()*s, np.median(v)*s, v.max()*s))
    vis = np.clip(a.astype(np.float32)*s, 0, 3000)/3000.0
    depthc = cv2.applyColorMap((vis*255).astype(np.uint8), cv2.COLORMAP_JET)
    out['depth'] = depthc

if grabbed.get('ir') is not None:
    ir = grabbed['ir']
    ia = to_np16(ir).astype(np.float32)
    log("IR:   %dx%d  均值=%.1f 最大=%.0f" % (ir.get_width(), ir.get_height(), ia.mean(), ia.max()))
    iga = cv2.normalize(ia, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out['ir'] = cv2.cvtColor(iga, cv2.COLOR_GRAY2BGR)

if grabbed['color'] is not None:
    c = grabbed['color']
    buf = np.frombuffer(c.get_data(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is not None:
        log("彩色: %dx%d  解码 OK" % (img.shape[1], img.shape[0]))
        out['color'] = cv2.rotate(img, cv2.ROTATE_180)   # 相机倒装，转正

for k, im in out.items():
    cv2.imwrite('/home/asus/nero/data/final_%s.jpg' % k, im)

if out:
    h = 400
    tiles = []
    for k in ('color', 'ir', 'depth'):
        if k in out:
            im = out[k]
            sc = h / im.shape[0]
            tiles.append(cv2.resize(im, (int(im.shape[1]*sc), h)))
    if tiles:
        comp = np.hstack(tiles)
        cv2.imwrite('/home/asus/nero/data/final_combo.jpg', comp)
        log("\n拼图: /home/asus/nero/data/final_combo.jpg %s" % (comp.shape,))

pipe.stop()
log("DONE")
