"""
高度問題診斷：是 RealSense 量錯，還是程式算錯？

做法：
  1. 手臂回 Home，相機連拍 LOCK_FRAMES 張 (跟主程式按 s 一樣)，算出主程式會用的塗膠路徑高度
  2. 你用示教器把「筆尖」輕輕碰到工件表面任一點 (不用移開相機畫面，深度已經拍好了)，在終端機按 Enter
     → 真實高度 = 碰到時的 TCP Z - Z_PAPER
  3. 每一點同時算：
       相機原始高度 = 那個位置的板面平面深度 - 原始深度 (不經過程式的濾波 / 高度圖 / 邊框掃描)
       程式高度     = 主程式路徑上最近一點的高度 (離碰觸點 3 mm 內才算)
  4. 按 q 結束 → 統計：
       相機誤差 = 相機原始 - 真實   → 大 = RealSense 的問題
       程式誤差 = 程式 - 相機原始   → 大 = 程式的問題

建議碰的點：高的地方、低的地方、薄的邊、厚的地方、畫面中央和角落各幾點 (8~15 點)。
另外也可以放幾塊已知高度的平整方塊 (例如量規塊、疊起來的板子) 一起量，
寬平面量得準、薄邊量不準 → 是 RealSense 對細邊的限制。

用法：python main/height_check.py      (結果存到 data/height_check/)
"""
import csv
import os
import time

import cv2
import numpy as np

import glue_edge as g

PATH_NEAR_MM = 3.0      # 碰觸點離路徑幾 mm 內，才拿路徑高度來比
RAW_R_PX = 1.5          # 相機原始高度取碰觸點周圍幾 px (640x480 基準，會依解析度放大)


def raw_height(depth, plane, u, v):
    """碰觸點周圍的原始深度 → (中位數高度, 最高高度, 有效像素數)"""
    r = max(1, int(round(RAW_R_PX * g.PX_SCALE)))
    ui, vi = int(round(u)), int(round(v))
    h_, w_ = depth.shape
    if not (r <= ui < w_ - r and r <= vi < h_ - r):
        return np.nan, np.nan, 0
    d = depth[vi - r:vi + r + 1, ui - r:ui + r + 1]
    us, vs = np.meshgrid(np.arange(ui - r, ui + r + 1), np.arange(vi - r, vi + r + 1))
    hh = (plane(us.astype(float), vs.astype(float)) - d)[d > 0]
    if hh.size == 0:
        return np.nan, np.nan, 0
    return float(np.median(hh)), float(np.max(hh)), int(hh.size)


def hmap_height(x, y):
    """主程式俯視高度圖在 (x, y) 附近 1 格內最高 (沒有 → nan)"""
    H = g.LAST_HMAP
    if not H:
        return np.nan
    hm, gs = H["hmap"], H["g"]
    c, r = int((x - H["x0"]) / gs), int((y - H["y0"]) / gs)
    win = hm[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
    win = win[win > 0]
    return float(win.max()) if win.size else np.nan


def capture(arm, pipeline):
    """回 Home、鎖定最大的工件，回傳 (畫面, 深度, 板面平面, 路徑 [(x, y, h)])"""
    arm.home()
    time.sleep(1.0)
    bg = g.load_background()
    g.build_aruco_exclude(pipeline)
    for _ in range(5):
        g.grab(pipeline)                                  # 丟掉剛移動完的幾張
    frame = g.grab(pipeline)
    cnts, _ = g.detect_objects(frame, bg)
    if not cnts:
        raise SystemExit("❌ 沒有偵測到工件 (底圖要先拍好，工件放在白板上)")
    cnt = max(cnts, key=cv2.contourArea)
    print(f"📸 連拍 {g.LOCK_FRAMES} 張鎖定工件…")
    lock_cnt, h, _ = g.lock_object(pipeline, bg, cnt)
    if lock_cnt is None:
        lock_cnt = cnt
    if g.LOCKED_DEPTH is None:
        raise SystemExit("❌ 沒有深度 (RealSense 深度沒開成功？)")
    depth = g.LOCKED_DEPTH.copy()
    g.CUR_HEIGHT = h
    _, path = g.make_path(lock_cnt, frame.shape)          # 用鎖定的深度算，跟主程式按 s 一樣
    plane = g.board_plane(lock_cnt, frame.shape, depth)
    if plane is None:
        raise SystemExit("❌ 量不到工件周圍的板面")
    if not path or len(path[0]) < 3:
        print("⚠️ 主程式沒有算出 3D 路徑 (只有單一高度)，只比較相機原始高度")
        path = [(x, y, g.obj_height()) for x, y in path] if path else []
    path = np.array(path, float) if path else np.zeros((0, 3))
    print(f"✅ 路徑 {len(path)} 點，高度 {path[:, 2].min():.1f} ~ {path[:, 2].max():.1f} mm"
          if len(path) else "⚠️ 沒有路徑")
    return frame, depth, plane, path


def main():
    out_dir = os.path.join(g.DATA_DIR, "height_check")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    arm = g.Arm()
    pipeline = g.rs.pipeline()
    g.start_camera(pipeline)
    g.load_calibration()
    print(f"\nZ_PAPER = {g.Z_PAPER:.3f} (筆尖碰板面的 Z；這個值錯，所有真實高度都會一起偏)")
    input("手臂會回 Home 拍照 (只會移動這一次)。工件放好後按 Enter 開始，Ctrl+C 取消 > ")
    frame, depth, plane, path = capture(arm, pipeline)
    g.imwrite_u(os.path.join(out_dir, f"{stamp}_frame.png"), frame)
    np.save(os.path.join(out_dir, f"{stamp}_depth.npy"), depth)
    np.save(os.path.join(out_dir, f"{stamp}_path.npy"), path)

    print("\n========== 碰觸量測 ==========")
    print("用示教器把筆尖「剛好碰到」工件表面 (不要壓)，在這裡按 Enter 記錄；q + Enter 結束")
    print(f"{'#':>3} {'X':>8} {'Y':>8} {'真實':>6} {'相機中':>6} {'相機高':>6} {'高度圖':>6} "
          f"{'路徑':>6} {'離路徑':>6} {'相機誤差':>8} {'程式誤差':>8}")
    rows = []
    while True:
        if input("> ").strip().lower() == "q":
            break
        x, y, z = arm.pose()[:3]
        h_true = z - g.Z_PAPER
        u, v = g.arm_to_pixel(x, y, h_true)
        h_med, h_max, n_px = raw_height(depth, plane, u, v)
        h_map = hmap_height(x, y)
        if len(path):
            d = np.hypot(path[:, 0] - x, path[:, 1] - y)
            j = int(np.argmin(d))
            h_path, d_path = float(path[j, 2]), float(d[j])
        else:
            h_path, d_path = np.nan, np.nan
        e_cam = h_med - h_true
        e_prog = (h_path - h_med) if d_path <= PATH_NEAR_MM else np.nan
        rows.append(dict(i=len(rows) + 1, x=x, y=y, z=z, u=u, v=v, true=h_true, cam_med=h_med, cam_max=h_max,
                         n_px=n_px, hmap=h_map, path=h_path, path_dist=d_path, err_cam=e_cam, err_prog=e_prog))

        def f(val, w=6):
            return f"{val:{w}.1f}" if np.isfinite(val) else f"{'-':>{w}}"
        print(f"{len(rows):3d} {x:8.2f} {y:8.2f} {f(h_true)} {f(h_med)} {f(h_max)} {f(h_map)} "
              f"{f(h_path)} {f(d_path)} {f(e_cam, 8)} {f(e_prog, 8)}")
        if n_px == 0:
            print("    ⚠️ 這個位置相機量不到深度 (反光 / 被擋住 / 太靠邊)")

    if not rows:
        return
    path_csv = os.path.join(out_dir, f"{stamp}_touch.csv")
    with open(path_csv, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def stat(key):
        a = np.array([r[key] for r in rows], float)
        a = a[np.isfinite(a)]
        return (len(a), float(a.mean()), float(a.std()), float(np.abs(a).max())) if len(a) else (0, 0, 0, 0)

    print("\n========== 結果 ==========")
    n, m, s, mx = stat("err_cam")
    print(f"相機誤差 (相機原始 - 真實)：{n} 點，平均 {m:+.2f}、標準差 {s:.2f}、最大 {mx:.2f} mm")
    n2, m2, s2, mx2 = stat("err_prog")
    print(f"程式誤差 (程式路徑 - 相機原始)：{n2} 點，平均 {m2:+.2f}、標準差 {s2:.2f}、最大 {mx2:.2f} mm"
          + ("" if n2 else "  (沒有碰在路徑 3 mm 內的點)"))
    tr = np.array([r["true"] for r in rows])
    ec = np.array([r["err_cam"] for r in rows])
    ok = np.isfinite(ec)
    if ok.sum() >= 4 and np.ptp(tr[ok]) > 10:
        k, b = np.polyfit(tr[ok], ec[ok], 1)
        print(f"相機誤差 vs 高度：每高 10 mm 多 {10 * k:+.2f} mm (常數 {b:+.2f})"
              + ("  → 誤差跟高度有關 (深度比例 / 相機高度 / 傾斜)" if abs(10 * k) > 0.3 else ""))
    print()
    if n and (abs(m) > 1.5 or s > 1.5):
        print("👉 相機原始深度本身就偏了 → RealSense 的問題為主 (看上面是固定偏移、跟高度有關、還是只有薄邊不準)")
    if n2 and (abs(m2) > 1.0 or s2 > 1.0):
        print("👉 程式算出來的高度跟相機原始差很多 → 程式 (高度圖 / 邊框掃描 / 平滑) 的問題")
    if n and n2 and abs(m) <= 1.5 and s <= 1.5 and abs(m2) <= 1.0 and s2 <= 1.0:
        print("👉 相機和程式都在 1~1.5 mm 內。如果實際畫還是不準，檢查 Z_PAPER、PEN_PRESS_MM、XY 偏移 (筆沒落在邊上)")
    print(f"\n已存到 {path_csv}")


if __name__ == "__main__":
    main()
