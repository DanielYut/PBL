"""
偏移量分析 (離線，不動手臂、不開相機)

讀 data/quality/ 底下每次驗證的資料，回答：
  1. 哪些次的資料能用 (有沒有手入鏡、工件被推動、曝光變了、墨跡太少)
  2. 筆尖偏移穩不穩定：每次「應該用的筆尖偏移」= 當時的筆尖偏移 − 量到的整體偏移，看各次是否一致
  3. 修正有沒有效：前後兩次之間改了筆尖偏移，量到的偏移有沒有照比例變化
  4. 偏移是哪一種 (用每個取樣點的偏差拆解)：
       固定平移 (筆尖偏移) / 往內或往外 / 比例 (離中心越遠越偏) / 高度透視 / 轉角 / 行進方向
  5. 跟工件在板子上的位置有沒有關係

用法 (在 main 資料夾)：
  python offset_analysis.py               # 分析全部
  python offset_analysis.py --since 2026-12-16
  python offset_analysis.py --pen spring  # 只看某支筆
  python offset_analysis.py --all         # 無效的也算進統計 (不建議)

輸出：終端機報告 + data/quality/offset_analysis.csv + data/quality/offset_analysis.png
舊資料 (加這個功能之前的) 沒有存當時的筆尖偏移 / 每點偏差 → 只列整體偏移和有效與否，不進 2~5 的統計
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glue_edge as g  # noqa: E402

OLD_CAM_CENTER_PX = (641.0, 412.0)   # 舊資料沒存相機參數 → 用這組近似值 (只用來判斷畫面有沒有變動)
OLD_CAM_HEIGHT_MM = 448.0
STABLE_STD_MM = 0.5                  # 各次「應該用的筆尖偏移」標準差小於這個 → 穩定
TERM_MIN_GAIN_MM = 0.1               # 加入某個成分後 RMS 至少降這麼多才算「有影響」


def load_runs(since=None):
    runs = []
    for d in sorted(glob.glob(os.path.join(g.QUALITY_DIR, "2*_*"))):
        rp = os.path.join(d, "result.json")
        if not os.path.exists(rp):
            continue
        with open(rp, encoding="utf-8") as fp:
            res = json.load(fp)
        q = res.get("quality", {})
        t = q.get("time", os.path.basename(d))
        if since and t < since:
            continue
        r = {"folder": d, "name": os.path.basename(d), "time": t, "q": q, "path": res.get("path_arm") or [],
             "geom": res.get("geometry") or {}, "meta": None, "det": None}
        mp = os.path.join(d, "meta.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as fp:
                r["meta"] = json.load(fp)
        dp = os.path.join(d, "detail.npz")
        if os.path.exists(dp):
            z = np.load(dp)
            r["det"] = {k: z[k] for k in z.files}
        runs.append(r)
    return runs


def check_old(r):
    """舊資料：用近似的相機參數重新判斷畫面有沒有變動 (筆尖偏移不知道 → 當 0，墨跡區留得夠寬不影響)"""
    b = g.imread_u(os.path.join(r["folder"], "before.png"))
    a = g.imread_u(os.path.join(r["folder"], "after.png"))
    if b is None or a is None or not r["path"]:
        return {"valid": False, "reasons": ["缺照片 / 路徑"]}
    g.CAM_CENTER_PX, g.CAM_HEIGHT_MM = OLD_CAM_CENTER_PX, OLD_CAM_HEIGHT_MM
    g.TOOL_OFFSET_X = g.TOOL_OFFSET_Y = 0.0
    return g.scene_check(b, a, r["path"], r["q"].get("coverage"))


def curvature(x, y, ccw):
    """每個取樣點的曲率 (1/mm)，+ = 往內彎 (凸角)；沿路徑平滑 ±3 點"""
    th = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    ds = np.maximum(np.hypot(np.gradient(x), np.gradient(y)), 1e-6)
    k = np.gradient(th) / ds * (1.0 if ccw else -1.0)
    return np.convolve(np.pad(k, 3, mode="wrap"), np.ones(7) / 7, "valid")


def decompose(runs):
    """
    每個取樣點：偏差 off (沿外法線 n，+ 往外) 用下面的成分做最小平方：
      平移 (每次各自一組 X, Y) ← 基本模型
      inout   : 常數 (整圈往外 / 往內)
      scale   : n·(p − 路徑中心) / 100  → 係數 = 每 100 mm 多偏幾 mm (標定比例 / 透視)
      height  : h / 相機高 · n·(p − 相機正下方)  → 係數 = 高度量錯的比例 (透視修正)
      corner  : 曲率 × 20  → 係數 = 半徑 20 mm 的彎道多偏幾 mm (轉角切內 / 甩外)
      dir     : 順 / 逆時針 (±1)  → 係數 = 筆往行進方向右 / 左側歪 (要兩種方向都跑過才算得出來)
    """
    rows, base_cols = [], []
    feats = {k: [] for k in ("inout", "scale", "height", "corner", "dir")}
    ys = []
    nrun = len(runs)
    for ri, r in enumerate(runs):
        det, meta = r["det"], r["meta"]
        off = det["off"]
        ok = np.isfinite(off)
        if ok.sum() < 20:
            continue
        x, y, h, n = det["x"], det["y"], det["h"], det["nrm"]
        ccw = bool(meta.get("ccw", True))
        cx, cy = x.mean(), y.mean()
        nad = meta.get("nadir_arm") or [cx, cy]
        H = meta.get("cam_height_mm") or OLD_CAM_HEIGHT_MM
        kap = curvature(x, y, ccw)
        for i in np.flatnonzero(ok):
            b = np.zeros(2 * nrun)
            b[2 * ri], b[2 * ri + 1] = n[i, 0], n[i, 1]
            base_cols.append(b)
            feats["inout"].append(1.0)
            feats["scale"].append((n[i, 0] * (x[i] - cx) + n[i, 1] * (y[i] - cy)) / 100.0)
            feats["height"].append(h[i] / H * (n[i, 0] * (x[i] - nad[0]) + n[i, 1] * (y[i] - nad[1])))
            feats["corner"].append(kap[i] * 20.0)
            feats["dir"].append(1.0 if ccw else -1.0)
            ys.append(off[i])
    if len(ys) < 50:
        return None
    B = np.array(base_cols)
    B = B[:, np.abs(B).sum(axis=0) > 0]
    yv = np.array(ys)
    F = {k: np.array(v) for k, v in feats.items()}
    if np.all(F["dir"] == F["dir"][0]):
        F.pop("dir")                                  # 只跑過一種方向 → 跟 inout 分不開

    def fit(cols):
        X = np.column_stack([B] + [F[c] for c in cols])
        coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
        return coef[B.shape[1]:], float(np.sqrt(np.mean((yv - X @ coef) ** 2)))

    _, rms0 = fit([])
    single = {}
    for c in F:
        cf, rms = fit([c])
        single[c] = (float(cf[0]), rms0 - rms)
    allc = list(F)
    cf_all, rms_all = fit(allc)
    raw = float(np.sqrt(np.mean(yv ** 2)))
    return {"n": len(yv), "raw_rms": raw, "rms_trans": rms0, "single": single,
            "full": dict(zip(allc, map(float, cf_all))), "rms_full": rms_all}


TERM_TEXT = {
    "inout": ("整圈往外 (+) / 往內 (-)", "mm", "調 DRAW_OFFSET_MM (反向)"),
    "scale": ("比例：離中心每 100 mm 多偏", "mm", "標定比例不準 → 重新做 Marker 標定 / 檢查相機高度"),
    "height": ("高度透視：高度量錯的比例", "", "相機高度 / 正下方點估錯 → 檢查 AUTO_CAM_HEIGHT、AUTO_CAM_CENTER"),
    "corner": ("轉角：半徑 20 mm 彎道多偏 (+ 往外)", "mm", "轉角被切 / 甩 → 降 RL_SPEED_GLUE 或調轉角平滑"),
    "dir": ("行進方向：逆時針 +、順時針 -", "mm", "筆往行進方向一側歪 → 筆座晃動 / 彈簧筆側向間隙"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="只看這個時間之後 (例如 2026-12-16)")
    ap.add_argument("--pen", help="只看某支筆 (meta 裡的 pen)")
    ap.add_argument("--all", action="store_true", help="無效的也算進統計")
    args = ap.parse_args()

    g.load_calibration()
    runs = load_runs(args.since)
    if not runs:
        print("沒有驗證資料 (data/quality/ 底下沒有資料夾)")
        return

    print(f"\n========== 偏移量分析：{len(runs)} 次驗證 ==========")
    print(f"{'時間':19s} {'有效':4s} {'覆蓋':>5s} {'偏移 X':>7s} {'偏移 Y':>7s} {'當時筆尖偏移':>15s} {'應該用的筆尖偏移':>17s}  原因 / 備註")
    table = []
    for r in runs:
        q, meta = r["q"], r["meta"]
        scene = meta["scene"] if meta else check_old(r)
        r["valid"] = bool(scene.get("valid"))
        bx, by = q.get("bias_x_mm"), q.get("bias_y_mm")
        to = meta.get("tool_offset") if meta else None
        imp = [to[0] - bx, to[1] - by] if (to and bx is not None) else None
        r["implied"] = imp
        if args.pen and (not meta or meta.get("pen") != args.pen):
            r["valid"] = False
            scene = dict(scene, reasons=list(scene.get("reasons", [])) + ["筆不符"])
        note = "；".join(scene.get("reasons", [])) + ("" if meta else ("；" if scene.get("reasons") else "") + "舊資料")
        fmt = lambda v: f"{v:+7.2f}" if v is not None else "      -"
        cov = q.get("coverage")
        print(f"{r['time']:19s} {'✅' if r['valid'] else '❌':3s} {cov if cov is not None else 0:5.0%} {fmt(bx)} {fmt(by)} "
              f"{(f'{to[0]:+6.2f},{to[1]:+6.2f}' if to else '-'):>15s} "
              f"{(f'{imp[0]:+6.2f},{imp[1]:+6.2f}' if imp else '-'):>17s}  {note}")
        table.append({"time": r["time"], "folder": r["name"], "valid": int(r["valid"]), "has_meta": int(bool(meta)),
                      "coverage": cov, "bias_x": bx, "bias_y": by,
                      "tool_offset_x": to[0] if to else None, "tool_offset_y": to[1] if to else None,
                      "implied_x": imp[0] if imp else None, "implied_y": imp[1] if imp else None,
                      "path_cx": float(np.mean([p[0] for p in r["path"]])) if r["path"] else None,
                      "path_cy": float(np.mean([p[1] for p in r["path"]])) if r["path"] else None,
                      "reasons": note})

    use = [r for r in runs if (r["valid"] or args.all)]
    full = [r for r in use if r["meta"] and r["det"] is not None]
    old_ok = [r for r in use if not r["meta"]]
    print(f"\n有效 {sum(r['valid'] for r in runs)} 次 (其中有完整資料 {len(full)} 次、舊資料 {len(old_ok)} 次)")

    # --- 2. 筆尖偏移穩不穩定 ---
    print("\n--- 1. 筆尖偏移穩定度 (各次「應該用的筆尖偏移」) ---")
    imps = np.array([r["implied"] for r in full if r["implied"]])
    if len(imps) >= 2:
        m, s = imps.mean(axis=0), imps.std(axis=0, ddof=1)
        print(f"  {len(imps)} 次：平均 X {m[0]:+.2f}, Y {m[1]:+.2f} mm；標準差 X {s[0]:.2f}, Y {s[1]:.2f} mm；"
              f"範圍 X {imps[:, 0].min():+.2f}~{imps[:, 0].max():+.2f}, Y {imps[:, 1].min():+.2f}~{imps[:, 1].max():+.2f}")
        if max(s) < STABLE_STD_MM:
            print(f"  → 穩定 (標準差 < {STABLE_STD_MM} mm)：建議筆尖偏移 X {m[0]:+.2f}, Y {m[1]:+.2f} mm "
                  f"(目前 {g.TOOL_OFFSET_X:+.2f}, {g.TOOL_OFFSET_Y:+.2f})")
        else:
            print(f"  → 不穩定 (標準差 ≥ {STABLE_STD_MM} mm)：偏移每次不一樣，單純修筆尖偏移修不好，看下面 3、4 找原因")
    elif len(imps) == 1:
        print(f"  只有 1 次有效完整資料：應該用 X {imps[0, 0]:+.2f}, Y {imps[0, 1]:+.2f} mm (至少要 2 次才能判斷穩定)")
    else:
        print("  還沒有有效的完整資料 (要用新版程式描邊 + 驗證，且畫面乾淨)")
    old_b = np.array([[r["q"]["bias_x_mm"], r["q"]["bias_y_mm"]] for r in old_ok if r["q"].get("bias_x_mm") is not None])
    if len(old_b):
        print(f"  (參考) 舊資料有效 {len(old_b)} 次的整體偏移：X {old_b[:, 0].mean():+.2f}±{old_b[:, 0].std():.2f}, "
              f"Y {old_b[:, 1].mean():+.2f}±{old_b[:, 1].std():.2f} mm — 不知道當時的筆尖偏移，只能參考")

    # --- 3. 修正有沒有效 ---
    print("\n--- 2. 修正效果 (相鄰兩次有效資料之間改了筆尖偏移) ---")
    shown = 0
    for a, b in zip(full, full[1:]):
        ta, tb = np.array(a["meta"]["tool_offset"]), np.array(b["meta"]["tool_offset"])
        d_to = tb - ta
        if np.hypot(*d_to) < 0.2:
            continue
        ba = np.array([a["q"]["bias_x_mm"], a["q"]["bias_y_mm"]])
        bb = np.array([b["q"]["bias_x_mm"], b["q"]["bias_y_mm"]])
        pred = ba + d_to                                    # 筆尖偏移改 Δ → 墨跡也移 Δ
        print(f"  {a['time']} → {b['time']}：筆尖偏移改了 X {d_to[0]:+.2f}, Y {d_to[1]:+.2f}；"
              f"偏移 {ba[0]:+.2f},{ba[1]:+.2f} → 實際 {bb[0]:+.2f},{bb[1]:+.2f} (預期 {pred[0]:+.2f},{pred[1]:+.2f}，"
              f"差 {np.hypot(*(bb - pred)):.2f} mm)")
        shown += 1
    if not shown:
        print("  還沒有「改過筆尖偏移、前後都有效」的資料")

    # --- 4. 成分拆解 ---
    print("\n--- 3. 偏移是哪一種 (每個取樣點的偏差拆解) ---")
    dec = decompose(full) if full else None
    if dec is None:
        print("  資料不夠 (要至少 1 次有效完整資料、50 個以上有墨跡的取樣點)")
    else:
        print(f"  {dec['n']} 個取樣點：原始 RMS {dec['raw_rms']:.2f} mm → 扣掉每次的平移後 {dec['rms_trans']:.2f} mm "
              f"→ 再扣掉下面全部成分 {dec['rms_full']:.2f} mm")
        for c, (cf1, gain) in sorted(dec["single"].items(), key=lambda kv: -kv[1][1]):
            name, unit, fix = TERM_TEXT[c]
            mark = "⚠️ 有影響" if gain >= TERM_MIN_GAIN_MM else "   影響小"
            print(f"  {mark}  {name}: {dec['full'][c]:+.2f}{unit} (單獨加入 RMS 降 {gain:.2f} mm)"
                  + (f" → {fix}" if gain >= TERM_MIN_GAIN_MM else ""))
        if "dir" not in dec["full"]:
            print("  (行進方向：只跑過一種方向，分不出來；想檢查就反方向描一次)")

    # --- 5. 位置 ---
    print("\n--- 4. 跟工件位置有沒有關係 ---")
    pos = [(np.mean([p[0] for p in r["path"]]), np.mean([p[1] for p in r["path"]]), *r["implied"])
           for r in full if r["implied"] and r["path"]]
    if len(pos) >= 3:
        P = np.array(pos)
        spread = float(np.hypot(*(P[:, :2].max(axis=0) - P[:, :2].min(axis=0))))
        if spread < 30:
            print(f"  工件位置只差 {spread:.0f} mm，太接近，看不出來 (要放板子不同位置各描幾次)")
        else:
            X = np.column_stack([np.ones(len(P)), P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()])
            for k, lab in ((2, "X"), (3, "Y")):
                cf, *_ = np.linalg.lstsq(X, P[:, k], rcond=None)
                print(f"  筆尖偏移 {lab}：工件每往 +X 100 mm 變 {cf[1] * 100:+.2f}、往 +Y 100 mm 變 {cf[2] * 100:+.2f} mm")
            print("  (變化 > 1 mm → 標定在板子不同區域不一致，建議重新標定或加多點修正)")
    else:
        print("  要至少 3 次有效完整資料 (而且工件放不同位置) 才能分析")

    # --- 輸出 ---
    out_csv = os.path.join(g.QUALITY_DIR, "offset_analysis.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows([{k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items()} for row in table])
    out_png = os.path.join(g.QUALITY_DIR, "offset_analysis.png")
    g.imwrite_u(out_png, plot(runs))
    print(f"\n💾 {out_csv}\n💾 {out_png}")


def plot(runs, size=600, span=8.0):
    """散佈圖：每次的整體偏移 (圓點) 與應該用的筆尖偏移 (方塊)；綠 = 有效、灰 = 無效"""
    img = np.full((size + 60, size, 3), 255, np.uint8)
    c = size // 2
    sc = size / (2 * span)
    for v in range(-int(span), int(span) + 1):
        col = (200, 200, 200) if v else (120, 120, 120)
        cv2.line(img, (int(c + v * sc), 0), (int(c + v * sc), size), col, 1)
        cv2.line(img, (0, int(c - v * sc)), (size, int(c - v * sc)), col, 1)
    to_px = lambda x, y: (int(c + np.clip(x, -span, span) * sc), int(c - np.clip(y, -span, span) * sc))
    for r in runs:
        bx, by = r["q"].get("bias_x_mm"), r["q"].get("bias_y_mm")
        if bx is None:
            continue
        col = (0, 170, 0) if r["valid"] else (170, 170, 170)
        cv2.circle(img, to_px(bx, by), 5, col, -1)
        if r.get("implied") and r["valid"]:
            p = to_px(*r["implied"])
            cv2.rectangle(img, (p[0] - 5, p[1] - 5), (p[0] + 5, p[1] + 5), (200, 80, 0), 2)
    cv2.putText(img, f"grid 1 mm, +X right, +Y up", (10, size + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "dot = measured bias (green valid / gray invalid)", (10, size + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "square = implied tool offset (valid, new data)", (10, size + 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 80, 0), 1)
    return img


if __name__ == "__main__":
    main()
