"""离线标定 —— 固定摄像头场景使用。

核心思想:摄像头固定 => 各路画面的几何关系不变 => 只需标定一次,
存下"把每路 warp 到全景画布"的查找表(remap)和融合权重;在线每帧
只做 remap + 加权融合,不再重新匹配特征,从而能实时。

标定产物(对每一路):
  - roi:        该路在全景画布中的位置 (x, y, w, h)
  - map_x/map_y: dst(画布局部)->src(原图) 的像素映射表,供 cv2.remap
  - weight:     融合权重(重叠区距离变换羽化),供加权平均
外加全景画布尺寸 canvas_size。

变换模型默认用"相似变换"(estimateAffinePartial2D:平移+旋转+均匀缩放),
与拼接选 SCANS 而非 PANORAMA 同理 —— 避免完整单应的透视累积把长卷拼弯。

匹配用 ClassicMatcher(ORB/SIFT):从相邻两图提特征点对应,供估计变换矩阵。
摄像头一旦移动,标定即失效,需重新标定。
"""

import cv2
import numpy as np

from .matchers import ClassicMatcher


def _pair_fit(img_a, img_b, matcher, model="affine", min_inliers=10):
    """求 img_b -> img_a 的 3x3 变换(B->A),并返回 RANSAC 内点对应。

    返回 (H, pa, pb):H 为变换;pa/pb 为内点在 A/B 图中的坐标 (N,2),
    供全局平差(_solve_global_similarity)联合优化、消除链式累积漂移。
    """
    pts_a, pts_b = matcher.match(img_a, img_b)
    if len(pts_a) < min_inliers:
        raise ValueError(f"相邻图匹配点过少({len(pts_a)}),无法标定。"
                         f"请检查相邻路重叠是否足够(15-30%)。")
    res = _fit_transform(pts_a, pts_b, model, min_inliers)
    if res is None:
        raise ValueError("变换估计失败(匹配点退化/内点过少)。")
    return res


def _fit_transform(pts_a, pts_b, model="affine", min_inliers=10):
    """从匹配点对拟合 B->A 变换 + RANSAC,返回 (H, pa_inl, pb_inl);失败返回 None
    (不抛异常,供跨时刻搜索逐组合试)。"""
    if len(pts_a) < min_inliers:
        return None
    if model == "translation":
        # 纯平移模型:只估 (dx, dy),不允许旋转/缩放。对"同一镜头横向摇摄"
        # 这种素材最稳——杜绝弱纹理/重复纹理上的错误匹配把某路压扁或转歪
        # (相似变换的多余自由度正是 cam01 被压扁、两端漂移的根源)。
        # 用平移专属 RANSAC:以每个匹配的平移为候选,数内点,取票最多者。
        d = pts_a - pts_b                       # 每个匹配给出的 B->A 平移
        thr2 = 5.0 * 5.0
        best_t, best_in = None, -1
        for k in range(len(d)):
            inl = int(np.count_nonzero(((d - d[k]) ** 2).sum(1) < thr2))
            if inl > best_in:
                best_in, best_t = inl, d[k]
        if best_t is None or best_in < min_inliers:
            return None
        m = ((d - best_t) ** 2).sum(1) < thr2   # 内点
        tx, ty = float(np.median(d[m, 0])), float(np.median(d[m, 1]))
        H = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], np.float64)
        return H, pts_a[m], pts_b[m]
    if model == "homography":
        H, mask = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, 5.0)
    else:  # 相似变换:长卷更平直,不会因透视累积而扭曲
        M, mask = cv2.estimateAffinePartial2D(
            pts_b, pts_a, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        H = np.vstack([M, [0, 0, 1]]) if M is not None else None
    if H is None or mask is None:
        return None
    m = mask.ravel().astype(bool)
    if int(m.sum()) < min_inliers:
        return None
    return H.astype(np.float64), pts_a[m], pts_b[m]


def _solve_global_similarity(n, ref, pairs):
    """全局相似变换平差:用所有相邻内点对应,一次线性最小二乘解出每路
    image_k -> 参考帧 的相似变换,避免链式累乘把每对的小误差累积到两端
    (表现为长卷整体倾斜/弯曲)。

    相似变换 S_k(x,y) = (a*x - b*y + c, b*x + a*y + d) 对参数 (a,b,c,d)
    线性,故可整体当一个线性方程组求解。参考帧固定为单位变换(锚定全局,
    无尺度/旋转自由度)。约束:对每对内点 m,要求 S_i(p_m) = S_j(q_m)。

    pairs: [(i, j, P, Q)],P/Q 为 (N,2) 内点(P 在图 i,Q 在图 j)。
    返回 [T_0..T_{n-1}](3x3),失败返回 None。
    """
    col = {}
    for k in range(n):
        if k != ref:
            col[k] = len(col) * 4
    if not col:
        return None
    nu = 4 * len(col)               # 每路 4 个未知数 (a,b,c,d)

    def place(A, r, k, ca, cb, cc, cd):
        """把图 k 的 (a,b,c,d) 系数列加进方程块 A/r;k 为参考帧时 a=1、
        其余 0,常数项折进右端 r。"""
        if k == ref:
            r -= ca                      # a*1 移到右端: A·θ = -常数
        else:
            base = col[k]
            A[:, base + 0] += ca
            A[:, base + 1] += cb
            A[:, base + 2] += cc
            A[:, base + 3] += cd

    rows, rhs = [], []
    for i, j, P, Q in pairs:
        N = len(P)
        if N == 0:
            continue
        px, py = P[:, 0], P[:, 1]
        qx, qy = Q[:, 0], Q[:, 1]
        ones, zeros = np.ones(N), np.zeros(N)
        # X 方程: a_i*px - b_i*py + c_i  - a_j*qx + b_j*qy - c_j = 0
        Ax, rx = np.zeros((N, nu)), np.zeros(N)
        place(Ax, rx, i,  px, -py,  ones, zeros)
        place(Ax, rx, j, -qx,  qy, -ones, zeros)
        # Y 方程: a_i*py + b_i*px + d_i  - a_j*qy - b_j*qx - d_j = 0
        Ay, ry = np.zeros((N, nu)), np.zeros(N)
        place(Ay, ry, i,  py,  px, zeros,  ones)
        place(Ay, ry, j, -qy, -qx, zeros, -ones)
        rows += [Ax, Ay]
        rhs += [rx, ry]

    if not rows:
        return None
    A = np.concatenate(rows, axis=0)
    b = np.concatenate(rhs, axis=0)
    try:
        theta, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None

    T = [None] * n
    for k in range(n):
        if k == ref:
            T[k] = np.eye(3)
        else:
            a, bb, c, d = theta[col[k]:col[k] + 4]
            T[k] = np.array([[a, -bb, c], [bb, a, d], [0, 0, 1]], np.float64)
    return T


def _graphcut_seams(warps, corners, valids):
    """用 OpenCV Graph-cut 在重叠区找最优接缝,返回每路的接缝掩膜(0/255 uint8);
    在重叠区只保留归属本路的像素。OpenCV detail 模块不可用/失败时返回 None
    (上层退回距离羽化)。需要 opencv-contrib-python。"""
    try:
        finder = cv2.detail_GraphCutSeamFinder("COST_COLOR")
        src = [w.astype(np.float32) / 255.0 for w in warps]   # 期望 32F 彩色
        masks = [cv2.UMat(v.copy()) for v in valids]          # 0/255,原地改写
        finder.find(src, corners, masks)
        out = [m.get() for m in masks]
        # 至少要有像素留下,否则视为失败
        if all(int((m > 0).sum()) == 0 for m in out):
            return None
        return out
    except Exception as e:
        print(f"[警告] Graph-cut 接缝不可用({e}),退回距离羽化。")
        return None


def _estimate_gains(images, cams, reg=0.1):
    """曝光补偿:解每路增益 g_i,使相邻重叠区亮度一致
    (经典增益补偿 min Σ N_ij·(g_i·I_i - g_j·I_j)^2,I 为重叠区均值)。

    增益归一到均值为 1(只补相对差异,不改全局亮度),并裁到合理范围。
    返回 (n,) 的增益数组。固定摄像头标定一次即可,故只需用标定帧估一次。

    reg 为【相对】正则强度(占数据项量级的比例,如 0.1=10%)。正则项"把增益
    拉向 1",必须与数据项 A[i,i]~Ii²·N(可达 1e8)同量级才有效;早期用固定
    reg=0.1 会被数据项彻底淹没 -> 解坍缩到 g≈0,归一时数值不稳,整批增益被夹到
    下限 0.2 -> 整张全景被 ×0.2 变得很暗。故按 A 对角均值缩放正则。
    """
    n = len(cams)
    gray_w, masks = [], []
    for img, c in zip(images, cams):
        mx, my = c["map_x"], c["map_y"]
        sh, sw = (int(v) for v in c["src_shape"])
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_w.append(cv2.remap(g, mx, my, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT).astype(np.float64))
        masks.append((mx >= 0) & (mx < sw) & (my >= 0) & (my < sh))

    A = np.zeros((n, n))
    b = np.zeros(n)
    for i in range(n):
        bxi, byi, bwi, bhi = (int(v) for v in cams[i]["roi"])
        for j in range(i + 1, n):
            bxj, byj, bwj, bhj = (int(v) for v in cams[j]["roi"])
            ox0, oy0 = max(bxi, bxj), max(byi, byj)
            ox1, oy1 = min(bxi + bwi, bxj + bwj), min(byi + bhi, byj + bhj)
            if ox0 >= ox1 or oy0 >= oy1:
                continue
            si = masks[i][oy0 - byi:oy1 - byi, ox0 - bxi:ox1 - bxi]
            sj = masks[j][oy0 - byj:oy1 - byj, ox0 - bxj:ox1 - bxj]
            both = si & sj
            N = int(both.sum())
            if N < 50:
                continue
            Ii = gray_w[i][oy0 - byi:oy1 - byi, ox0 - bxi:ox1 - bxi][both].mean()
            Ij = gray_w[j][oy0 - byj:oy1 - byj, ox0 - bxj:ox1 - bxj][both].mean()
            A[i, i] += Ii * Ii * N
            A[j, j] += Ij * Ij * N
            A[i, j] -= Ii * Ij * N
            A[j, i] -= Ii * Ij * N
    # 正则强度按数据规模缩放(否则固定值被淹没,解坍缩 -> 全景变暗,见 docstring)
    dd = np.diag(A).copy()
    scale = dd[dd > 0].mean() if np.any(dd > 0) else 1.0
    lam = reg * scale
    A += np.eye(n) * lam          # 正则:把增益拉向 1,避免退化
    b += lam
    try:
        g = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.ones(n, np.float32)
    # 解退化(非有限/整体非正)时退回不补偿——总比把画面整体压暗安全
    if not np.all(np.isfinite(g)) or np.median(g) <= 0:
        return np.ones(n, np.float32)
    g = np.clip(g, 0.2, 5.0)
    g = g / g.mean()              # clip 后均值必为正,归一到均值 1(不改全局亮度)
    return g.astype(np.float32)


def _inner_crop_rect(mask):
    """从覆盖掩膜求最大无黑边内接矩形(x0,y0,x1,y1,右/下为开区间)。

    与 stitcher.crop_black_border 同思路:从外接框出发,反复把"覆盖率
    最低的那条边"向内收一格,直到四边全覆盖 —— 优先收窄两端黑三角,
    而非整片裁掉顶部。这里作用在标定的覆盖掩膜上,一次算定,实时直接套用。
    """
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    top, bottom = int(ys.min()), int(ys.max())
    left, right = int(xs.min()), int(xs.max())
    for _ in range(mask.shape[0] + mask.shape[1]):
        if top >= bottom or left >= right:
            break
        cov = {
            "top":    mask[top, left:right + 1].mean(),
            "bottom": mask[bottom, left:right + 1].mean(),
            "left":   mask[top:bottom + 1, left].mean(),
            "right":  mask[top:bottom + 1, right].mean(),
        }
        worst = min(cov, key=cov.get)
        if cov[worst] >= 1.0 - 1e-9:
            break
        if worst == "top":
            top += 1
        elif worst == "bottom":
            bottom -= 1
        elif worst == "left":
            left += 1
        else:
            right -= 1
    return left, top, right + 1, bottom + 1


def estimate_calibration(images, matcher: ClassicMatcher, model="affine", ref=None,
                         exposure=True, seam=False):
    """估计标定:把多路画面对齐到统一全景画布,生成 remap 表与融合权重。

    exposure=True 时额外做曝光补偿:估各路增益,折进融合权重(合成 warped×weight
    即等于"先增益再融合"),消除路间亮度跳变,实时零额外开销。

    seam=True 时用 Graph-cut 在重叠区找一条最优接缝(标定期算一次),把融合权重
    从"全重叠带距离羽化"换成"接缝两侧硬归属 + 窄羽化":重叠区每像素基本只来自
    一路,消除静态错位/视差的重影;接缝沿"两图最像"处走,配合曝光补偿不露缝。
    合成端不变(仍是 warped×weight),实时零额外开销。
    """
    n = len(images)
    if n < 2:
        raise ValueError("至少需要 2 路画面才能标定。")
    if ref is None:
        ref = n // 2   # 用中间帧作参考,减小累积误差向两端漂移

    # 1. 相邻变换 + 内点对应:pair_T[i] 把图(i+1)映射到图(i)
    pair_T, pairs = [], []
    for i in range(n - 1):
        H, pa, pb = _pair_fit(images[i], images[i + 1], matcher, model)
        pair_T.append(H)
        pairs.append((i, i + 1, pa, pb))   # pa 在图 i,pb 在图 i+1
    return _finish_calibration(images, pair_T, pairs, model, ref, exposure, seam)


def _pick_richest(frames):
    """从一段帧里挑对比度最高(内容最丰富)的一帧,作代表帧(供画布尺寸+曝光)。"""
    best, bs = frames[0], -1.0
    for f in frames:
        s = float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).std())
        if s > bs:
            bs, best = s, f
    return best


def estimate_calibration_temporal(buffers, matcher: ClassicMatcher, model="affine",
                                  ref=None, exposure=True, seam=False,
                                  min_inliers=10):
    """直播路径标定:输入每路一段【时间缓冲】(buffers[c] = 该路若干帧,各路
    同一索引=同一时刻),为每相邻对在整段缓冲里挑"匹配最多的时刻"估变换。

    适合内容随时间出现的素材(水墨动画/偶发运动)——不要求某一刻所有路同时
    有纹理。摄像头固定 => 相邻几何不随时间变,各对用各自最佳时刻估的变换可统一
    平差。文件(经推流)与真实摄像头走同一逻辑。
    """
    n = len(buffers)
    if n < 2:
        raise ValueError("至少需要 2 路才能标定。")
    if ref is None:
        ref = n // 2
    if min(len(b) for b in buffers) < 1:
        raise ValueError("缓冲为空,无法标定。")

    # 每帧特征只算一次(跨时刻搜索要反复用,见 ClassicMatcher.detect_compute)。
    feats = [[matcher.detect_compute(f) for f in buf] for buf in buffers]

    pair_T, pairs = [], []
    for i in range(n - 1):
        # 跨时刻搜索:cam_i 任一帧 × cam_{i+1} 任一帧,找内点最多的组合。
        # 直播各路不同步 / 内容随时间出现时,同一时刻未必对得上,跨时刻才行。
        best = None
        done = False
        for k1, d1 in feats[i]:
            if d1 is None or len(k1) < min_inliers:
                continue
            for k2, d2 in feats[i + 1]:
                if d2 is None or len(k2) < min_inliers:
                    continue
                pa, pb = matcher.match_features(k1, d1, k2, d2)
                res = _fit_transform(pa, pb, model, min_inliers)
                if res is None:
                    continue
                H, pai, pbi = res
                if best is None or len(pai) > best[0]:
                    best = (len(pai), H, pai, pbi)
                    if best[0] >= 30:        # 已足够好,提前结束该对(省时)
                        done = True
                        break
            if done:
                break
        if best is None:
            raise ValueError(
                f"第 {i + 1}-{i + 2} 路在整段缓冲里都匹配不上"
                f"(重叠不足/纹理太弱/顺序不对?)。")
        print(f"  [标定] 第 {i + 1}-{i + 2} 对:最佳匹配 {best[0]} 点")
        pair_T.append(best[1])
        pairs.append((i, i + 1, best[2], best[3]))

    rep = [_pick_richest(b) for b in buffers]
    return _finish_calibration(rep, pair_T, pairs, model, ref, exposure, seam)


def _finish_calibration(images, pair_T, pairs, model, ref, exposure, seam):
    """给定每路代表帧 + 相邻变换/内点对应,完成后半段:全局平差 → 画布 →
    remap → 权重 → 曝光 → 接缝 → 裁剪。两种标定入口共用。"""
    n = len(images)
    # 2. 累积到参考帧坐标系:T_ref[i] 把图 i 映射到参考帧。
    #    先用链式累乘做初值/兜底(同时也是 homography 模型的唯一解法)。
    T_ref = [None] * n
    T_ref[ref] = np.eye(3)
    for i in range(ref + 1, n):            # 参考右侧
        T_ref[i] = T_ref[i - 1] @ pair_T[i - 1]
    for i in range(ref - 1, -1, -1):       # 参考左侧
        T_ref[i] = T_ref[i + 1] @ np.linalg.inv(pair_T[i])

    # 相似变换模型:用全局平差替换链式结果,消除累积漂移(长卷不再整体倾斜)。
    # 纯平移(translation)模型不做相似平差——链式累加本身即最优(无旋转/缩放
    # 自由度可漂移),再套相似平差反而会把旋转/缩放放回来。homography 同样不平差。
    if model == "affine":
        T_global = _solve_global_similarity(n, ref, pairs)
        if T_global is not None:
            T_ref = T_global

    # 3. 求全景画布范围(所有图四角变换后的包围盒)
    def warped_corners(i, M):
        h, w = images[i].shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(c, M).reshape(-1, 2)

    all_xy = np.concatenate([warped_corners(i, T_ref[i]) for i in range(n)])
    xmin, ymin = np.floor(all_xy.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_xy.max(axis=0)).astype(int)
    canvas_w, canvas_h = int(xmax - xmin), int(ymax - ymin)
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)

    # 4. 为每路生成局部 remap 表 + 融合权重(只覆盖该路在画布上的区域)
    cams = []
    seam_warps, seam_valids, seam_corners = [], [], []   # Graph-cut 接缝用
    for i in range(n):
        full_T = T @ T_ref[i]                       # 图 i -> 全景画布
        h, w = images[i].shape[:2]
        wc = warped_corners(i, full_T)
        bx = max(int(np.floor(wc[:, 0].min())), 0)
        by = max(int(np.floor(wc[:, 1].min())), 0)
        bxe = min(int(np.ceil(wc[:, 0].max())), canvas_w)
        bye = min(int(np.ceil(wc[:, 1].max())), canvas_h)
        bw, bh = bxe - bx, bye - by
        if bw <= 0 or bh <= 0:
            raise ValueError(f"第 {i + 1} 路 warp 后无有效区域。")

        # dst(局部画布坐标)-> src(原图坐标)映射
        T_inv = np.linalg.inv(full_T)
        ux, uy = np.meshgrid(np.arange(bx, bx + bw), np.arange(by, by + bh))
        dst = np.stack([ux.ravel(), uy.ravel(), np.ones(ux.size)])
        src = T_inv @ dst
        sx = (src[0] / src[2]).reshape(bh, bw).astype(np.float32)
        sy = (src[1] / src[2]).reshape(bh, bw).astype(np.float32)

        # 有效掩膜 + 距离变换羽化(边缘权重低,中心高 -> 重叠区平滑过渡)
        valid = ((sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)).astype(np.uint8) * 255
        # 四周补一圈 0,确保 distanceTransform 总能找到背景边界。否则当某路
        # warp 后填满整个局部窗口(无无效像素,常见于接近参考帧的路)时,
        # distanceTransform 会返回 FLT_MAX(~3.4e38),合成时溢出成 inf,
        # 归一化后被 clip 成纯白 —— 表现为画面中间一块白斑。
        padded = cv2.copyMakeBorder(valid, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
        weight = dist[1:-1, 1:-1].astype(np.float32)

        cams.append({
            "roi": np.array([bx, by, bw, bh], dtype=np.int32),
            "src_shape": np.array([h, w], dtype=np.int32),   # GPU grid 归一化需要
            "map_x": sx, "map_y": sy, "weight": weight,
        })
        if seam:
            seam_warps.append(cv2.remap(images[i], sx, sy, cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT))
            seam_valids.append(valid)
            seam_corners.append((bx, by))

    # 4.3 Graph-cut 接缝:用最优接缝掩膜(窄羽化)替换距离羽化权重。失败则保留羽化。
    if seam:
        seam_masks = _graphcut_seams(seam_warps, seam_corners, seam_valids)
        if seam_masks is not None:
            for c, sm in zip(cams, seam_masks):
                soft = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 3.0)
                c["weight"] = soft

    # 预归一化权重:每个画布像素的总权重在标定后是恒定的,提前把各路权重
    # 除以总权重(使覆盖同一像素的各路权重之和为 1)。在线合成就只需加权
    # 累加,省掉每帧的权重累加与全画布除法 —— 数学等价,质量不变,但快很多。
    wsum = np.zeros((canvas_h, canvas_w), np.float32)
    for c in cams:
        bx, by, bw, bh = (int(v) for v in c["roi"])
        wsum[by:by + bh, bx:bx + bw] += c["weight"]
    coverage = wsum > 0                       # 裁黑边前先记录覆盖区
    wsum[wsum == 0] = 1.0   # 无覆盖区保持 0 权重,避免除零
    for c in cams:
        bx, by, bw, bh = (int(v) for v in c["roi"])
        c["weight"] = (c["weight"] / wsum[by:by + bh, bx:bx + bw]).astype(np.float32)

    # 4.5 曝光补偿:估各路增益,折进融合权重(归一权重已 sum=1,乘 gain 后
    #     合成 warped×weight 即"先增益再融合";单路区直接×gain,重叠区为
    #     增益校正后的加权平均)。增益≈1 时(本就无亮度差)等于不动,安全。
    gains = np.ones(n, np.float32)
    if exposure:
        gains = _estimate_gains(images, cams)
        for c, gi in zip(cams, gains):
            c["weight"] = (c["weight"] * gi).astype(np.float32)

    # 5. 由覆盖区求一次无黑边内接矩形(crop)。合成器按全画布累加后裁到此框,
    #    去掉倾斜留下的黑三角和上下黑边。canvas_size 对外暴露为裁剪后尺寸
    #    (writer/显示按它),full_canvas_size 供合成累加缓冲分配。
    x0, y0, x1, y1 = _inner_crop_rect(coverage)
    return {
        "canvas_size": np.array([x1 - x0, y1 - y0], dtype=np.int32),
        "full_canvas_size": np.array([canvas_w, canvas_h], dtype=np.int32),
        "crop": np.array([x0, y0, x1, y1], dtype=np.int32),
        "gains": gains,                 # 信息用(已折进权重,合成无需再乘)
        "cams": cams,
    }


def save_calibration(calib, path):
    """把标定结果存成单个压缩 .npz。"""
    cs = calib["canvas_size"]
    arrays = {"canvas_size": cs,
              "full_canvas_size": calib.get("full_canvas_size", cs),
              "crop": calib.get("crop",
                                np.array([0, 0, int(cs[0]), int(cs[1])], np.int32)),
              "gains": calib.get("gains",
                                 np.ones(len(calib["cams"]), np.float32)),
              "num_cams": np.array([len(calib["cams"])], dtype=np.int32)}
    for i, c in enumerate(calib["cams"]):
        arrays[f"cam{i}_roi"] = c["roi"]
        arrays[f"cam{i}_src_shape"] = c["src_shape"]
        arrays[f"cam{i}_map_x"] = c["map_x"]
        arrays[f"cam{i}_map_y"] = c["map_y"]
        arrays[f"cam{i}_weight"] = c["weight"]
    np.savez_compressed(path, **arrays)


def load_calibration(path):
    """读回标定结果。

    向后兼容旧标定文件:无 full_canvas_size/crop 字段时,full=canvas、
    crop=全画布(即不裁剪),行为与旧版一致。
    """
    data = np.load(path)
    n = int(data["num_cams"][0])
    cams = [{
        "roi": data[f"cam{i}_roi"],
        "src_shape": data[f"cam{i}_src_shape"],
        "map_x": data[f"cam{i}_map_x"],
        "map_y": data[f"cam{i}_map_y"],
        "weight": data[f"cam{i}_weight"],
    } for i in range(n)]
    cs = data["canvas_size"]
    full = data["full_canvas_size"] if "full_canvas_size" in data.files else cs
    crop = (data["crop"] if "crop" in data.files
            else np.array([0, 0, int(cs[0]), int(cs[1])], np.int32))
    gains = data["gains"] if "gains" in data.files else np.ones(n, np.float32)
    return {"canvas_size": cs, "full_canvas_size": full, "crop": crop,
            "gains": gains, "cams": cams}
