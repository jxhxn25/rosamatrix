import math
import random
import sys

import numpy as np
import pygame

WINDOW_SIZE = (1000, 800)
FPS = 60
SPEED = 1.0
DENSITY = 0.85
GLOW = 1.0

FINAL_MESSAGE = "Para ti, con amor. - Johan"

FONT_NAMES = "dejavusansmono,consolas,menlo,couriernew,monospace"
TEXT_FONT_NAMES = "georgia,palatino,garamond,timesnewroman,dejavuserif,serif"

WORDS = ["love", "bloom()", "import love", "dream()", "grow()",
         "while True:", "hope", "life", "beautiful", "create()"]
SYMBOLS = ["*", "+", ".", "♥"]
STEM_SYMBOLS = ["|", "(", ")"]

# Colores Rosa Neón
COLOR_OUTER = (130, 15, 80)
COLOR_MIDDLE = (220, 30, 120)
COLOR_INNER = (255, 105, 180)
COLOR_CENTER = (255, 230, 150)
COLOR_GREEN = (30, 200, 120)

COLOR_SPARK = (255, 255, 255)
COLOR_SEED = (255, 150, 200)
TEXT_COLOR = (255, 220, 230)

# Colores Matrix (Binario)
COLOR_BIN = (0, 255, 80)

T_SEED_FALL = (0.0, 2.5)
T_STEM = (3.0, 6.0)
T_LEAF = (5.5, 9.0)
T_SEPAL = (6.0, 8.0)
T_OUTER = (7.5, 12.0)
T_INNER = (10.5, 15.0)
T_CENTER = (14.0, 17.0)
OPEN_START = 17.5
OPEN_DUR = 7.0

VW, VH = 1000, 800
HEAD_X, HEAD_Y = 500.0, 265.0
UNIT = 175.0
STEM_BASE_Y = 715.0
STEM_BOW = 34.0
STEM_SWAY = 5.0
TILT_CLOSED, TILT_OPEN = 0.45, 0.85

TOKENS = WORDS + SYMBOLS + STEM_SYMBOLS
WORD_IDS = list(range(len(WORDS)))
LONG_IDS = [i for i in WORD_IDS if len(TOKENS[i]) > 8]
SHORT_IDS = [i for i in WORD_IDS if len(TOKENS[i]) <= 8]
SYM_IDS = list(range(len(WORDS), len(WORDS) + len(SYMBOLS)))
STEM_IDS = list(range(len(WORDS) + len(SYMBOLS), len(TOKENS)))
SINGLE = np.array([len(t) == 1 for t in TOKENS])

SIZES = [8, 9, 10, 11, 13, 15, 17, 19]
NSZ = len(SIZES)
PALETTE_BASE = [COLOR_OUTER, COLOR_MIDDLE, COLOR_INNER, COLOR_CENTER, COLOR_GREEN]
NPAL = len(PALETTE_BASE)
PAL_OUTER, PAL_MIDDLE, PAL_INNER, PAL_CENTER, PAL_GREEN = range(5)
NLV = 8
ANG_STEP, ANG_ZERO, NA = 15, 6, 13

LAYER_A0_CLOSED = np.array([0.70, 0.60, 0.48, 0.36, 0.26, 1.75])
LAYER_A0_OPEN = np.array([1.30, 1.05, 0.80, 0.55, 0.30, 2.45])
LAYER_CURL_CLOSED = np.array([-1.30, -1.15, -0.95, -0.75, -0.55, -0.25])
LAYER_CURL_OPEN = np.array([0.50, 0.40, 0.25, 0.10, 0.00, 0.45])
LAYER_LEN = np.array([1.00, 0.86, 0.70, 0.54, 0.40, 0.46])
LAYER_W = np.array([0.66, 0.54, 0.44, 0.35, 0.27, 0.13])
LAYER_R0 = np.array([0.30, 0.24, 0.18, 0.13, 0.08, 0.16])
LAYER_R0_CLOSED = np.array([0.20, 0.16, 0.12, 0.09, 0.06, 0.12])
LAYER_Z0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.08])
LAYER_DELAY = np.array([0.0, 1.5, 3.0, 4.5, 6.0, 0.0])
LAYER_COUNT = [5, 5, 4, 4, 3, 5]
LAYER_PHASE = [0.0, 0.63, 0.30, 1.05, 0.50, 0.31]
LAYER_GRID = [(15, 10), (12, 9), (10, 8), (8, 7), (7, 5), (6, 4)]
LAYER_EDGE = [26, 24, 20, 16, 12, 8]
LAYER_PAL = [PAL_OUTER, PAL_MIDDLE, PAL_MIDDLE, PAL_INNER, PAL_INNER, PAL_GREEN]
TOTAL_OPEN = OPEN_DUR + float(LAYER_DELAY.max())
T_TEXT = OPEN_START + TOTAL_OPEN + 1.0

LEAVES = [(0.20, -1, 0.95, 0.30), (0.30, +1, 0.95, 0.26),
          (0.43, -1, 0.80, 0.40), (0.52, +1, 0.78, 0.36)]
LEAF_H = np.array([l[0] for l in LEAVES])
LEAF_SIDE = np.array([l[1] for l in LEAVES], dtype=float)
LEAF_LEN = np.array([l[2] for l in LEAVES])
LEAF_LIFT = np.array([l[3] for l in LEAVES])

STEM, LEAF, PETAL, CENTER = 0, 1, 2, 3
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))

EXPLOSION_START = 22.0
EXPLOSION_PEAK = 25.0
RESET_TIME = 32.0

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

def smootherstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)

def width_profile(u):
    u = np.clip(u, 1e-4, 1.0)
    return 1.2 * np.sin(np.pi * u) ** 0.45 * (0.55 + 0.45 * u)

def petal_eval(u, v, a0, c, L, W, r0, z0, phi, ok, ph, T, ov, ct, st, cx, cy):
    c = np.where(np.abs(c) < 1e-3, 1e-3, c)
    a = a0 + c * u
    s = L / c * (np.cos(a0) - np.cos(a))
    z = L / c * (np.sin(a) - np.sin(a0)) + z0
    w = W * width_profile(u)
    R = s + r0
    ang = phi + np.clip(v * w / np.maximum(R, 0.14), -1.3, 1.3)
    z = z + 0.10 * ok * u * v * v + 0.03 * ov * u * u * np.sin(4.0 * v + 6.0 * u - 1.7 * T + ph)
    Xw = R * np.cos(ang)
    Yw = R * np.sin(ang)
    sx = cx + Xw * UNIT
    sy = cy - (z * ct - Yw * st) * UNIT
    dep = Yw * ct + z * st
    return sx, sy, dep

def make_ramp(base):
    ramp = []
    for i in range(NLV):
        t = i / (NLV - 1)
        if t <= 0.72:
            k = 0.16 + 0.84 * (t / 0.72)
            col = tuple(int(ch * k) for ch in base)
        else:
            m = (t - 0.72) / 0.28 * 0.75
            col = tuple(int(ch + (hl - ch) * m) for ch, hl in zip(base, COLOR_SPARK))
        ramp.append(col)
    return ramp

class GlyphCache:
    def __init__(self):
        self.fonts = {}
        self.cache = {}
        self.ramps = [make_ramp(c) for c in PALETTE_BASE]
        m = self.font(12).metrics("♥")
        self.heart_ok = bool(m) and m[0] is not None

    def font(self, px):
        f = self.fonts.get(px)
        if f is None:
            f = pygame.font.SysFont(FONT_NAMES, px)
            self.fonts[px] = f
        return f

    def make(self, key):
        rest, ab = divmod(key, NA)
        rest, lv = divmod(rest, NLV)
        rest, pal = divmod(rest, NPAL)
        tok, sz = divmod(rest, NSZ)
        text = TOKENS[tok]
        if text == "♥" and not self.heart_ok:
            text = "*"
        surf = self.font(SIZES[sz]).render(text, True, self.ramps[pal][lv])
        if ab != ANG_ZERO:
            surf = pygame.transform.rotate(surf, (ab - ANG_ZERO) * ANG_STEP)
        surf = surf.convert_alpha()
        self.cache[key] = surf
        return surf

def pick_petal_token(rng, size):
    r = rng.random()
    if size >= 5 and r < 0.40: return rng.choice(WORD_IDS)
    if size >= 3 and r < 0.38: return rng.choice(SHORT_IDS)
    if size >= 2 and r < 0.20: return rng.choice(SHORT_IDS)
    return rng.choice(SYM_IDS + SYM_IDS[:3])

def pick_small_token(rng, size):
    r = rng.random()
    if size >= 3 and r < 0.35 and SHORT_IDS: return rng.choice(SHORT_IDS)
    return rng.choice(SYM_IDS)

def pick_stem_token(rng, size):
    r = rng.random()
    if size >= 1 and r < 0.08:
        return TOKENS.index("grow()") if "grow()" in TOKENS else rng.choice(SHORT_IDS)
    if r < 0.62: return rng.choice(STEM_IDS)
    return rng.choice(SYM_IDS[:3])

# --- PARTÍCULA BINARIA ULTRA RÁPIDA ---
class BinaryParticle:
    _font_cache = {} 

    def __init__(self, x, y, rng):
        self.x = x
        self.y = y
        # Física simple pero expansiva
        self.vx = rng.uniform(-300, 300)
        self.vy = rng.uniform(-400, 100)
        
        self.life = 0
        self.max_life = rng.uniform(2.0, 4.5)
        self.char = rng.choice(["0", "1"])
        self.size = rng.choice(SIZES[1:6])
        
        if self.size not in BinaryParticle._font_cache:
            BinaryParticle._font_cache[self.size] = pygame.font.SysFont("consolas,monospace", self.size)
        self.font = BinaryParticle._font_cache[self.size]

    def update(self, dt):
        self.life += dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 400 * dt # Gravedad

    def draw(self, scene):
        if self.life > self.max_life: return
        
        fade = min(1.0, (self.max_life - self.life) / 1.5)
        color_progress = min(1.0, self.life / 1.5)
        
        r = COLOR_INNER[0] * (1 - color_progress) + COLOR_BIN[0] * color_progress
        g = COLOR_INNER[1] * (1 - color_progress) + COLOR_BIN[1] * color_progress
        b = COLOR_INNER[2] * (1 - color_progress) + COLOR_BIN[2] * color_progress
        
        col = (int(r * fade), int(g * fade), int(b * fade))
        
        if sum(col) > 20:
            surf = self.font.render(self.char, True, col)
            scene.blit(surf, (int(self.x), int(self.y)))


class SeedOfLight:
    def __init__(self):
        self.start_y = -50
        self.target_y = STEM_BASE_Y - 10
        self.x = HEAD_X + 5
        self.y = self.start_y
        self.state = 0
        self.trail = []

    def update(self, T, dt):
        if self.state == 0:
            t_fall = min(1.0, T / T_SEED_FALL[1])
            e = t_fall * t_fall
            self.y = self.start_y + (self.target_y - self.start_y) * e
            self.trail.append([self.x + random.uniform(-3, 3), self.y + random.uniform(0, 15), 1.0])
            for tr in self.trail: tr[2] -= dt * 2.5
            self.trail = [tr for tr in self.trail if tr[2] > 0]
            if T >= T_SEED_FALL[1]:
                self.state = 1
                self.explode(T)

    def explode(self, T):
        for _ in range(40):
            ang = random.uniform(0, math.pi * 2)
            vel = random.uniform(50, 250)
            self.trail.append([self.x, self.y, 1.0, math.cos(ang)*vel, math.sin(ang)*vel])

    def draw(self, scene, T):
        if self.state == 0:
            for x, y, life in self.trail:
                c = int(200 * life)
                if c > 5:
                    pygame.draw.circle(scene, (c, int(c*0.4), int(c*0.7)), (int(x), int(y)), int(3 * life))
            pulse = 1.0 + 0.2 * math.sin(T * 20)
            r = int(8 * pulse)
            pygame.draw.circle(scene, (150, 50, 100), (int(self.x), int(self.y)), r + 4)
            pygame.draw.circle(scene, COLOR_SEED, (int(self.x), int(self.y)), r)
            pygame.draw.circle(scene, (255, 255, 255), (int(self.x), int(self.y)), max(1, r - 4))
        elif self.state == 1:
            for i in range(0, len(self.trail), 5):
                if len(self.trail[i]) == 5:
                    x, y, life, vx, vy = self.trail[i]
                    if life > 0:
                        c = int(255 * life)
                        pygame.draw.circle(scene, (c, int(c*0.5), int(c*0.8)), (int(x), int(y)), int(4 * life))
            
    def update_particles(self, dt):
        if self.state == 1:
            for tr in self.trail:
                if len(tr) == 5:
                    tr[0] += tr[3] * dt
                    tr[1] += tr[4] * dt
                    tr[4] += 150 * dt
                    tr[2] -= dt * 1.5

class World:
    def __init__(self, seed=None):
        self.glyphs = GlyphCache()
        self.text_font = pygame.font.SysFont(TEXT_FONT_NAMES, 32, italic=True)
        self.text_surf = self.text_font.render(FINAL_MESSAGE, True, TEXT_COLOR).convert_alpha()
        
        self.bg_surf = pygame.Surface((VW, VH)).convert()
        for y in range(VH):
            dist = abs(y - HEAD_Y) / VH
            val = int(15 * (1 - dist) + 2)
            pygame.draw.line(self.bg_surf, (val//2, val//4, val), (0, y), (VW, y))
        
        self.binary_particles = []
        self.seed = SeedOfLight()
        self.is_destroyed = False
        self.build(seed)

    def build(self, seed=None):
        self.seed = SeedOfLight()
        self.is_destroyed = False
        self.binary_particles = []
        rng = random.Random(seed)
        nrng = np.random.default_rng(seed)
        self.rng = rng
        sd = math.sqrt(DENSITY)
        rows = []

        n = max(40, int(330 * DENSITY))
        for i in range(n):
            h = (i + rng.random()) / n
            edge = rng.random() < 0.45
            v = rng.choice((-1, 1)) * rng.uniform(0.85, 1.0) if edge else rng.uniform(-0.8, 0.8)
            size = rng.choice((0, 1, 1, 2))
            lvl = (4.2 if edge else 2.6) + rng.random() * 0.9 + 0.5 * h
            tl = T_STEM[0] + (T_STEM[1] - T_STEM[0]) * (0.92 * h + 0.08 * rng.random())
            rows.append((STEM, 0, h, v, pick_stem_token(rng, size), size, PAL_GREEN, lvl, tl))

        for li in range(len(LEAVES)):
            nu, nv = max(4, int(11 * sd)), max(3, int(7 * sd))
            frac = li / len(LEAVES)
            def leaf_tl(u): return T_LEAF[0] + (T_LEAF[1] - T_LEAF[0]) * min(1.0, 0.75 * frac + 0.13 * u + 0.12 * rng.random())
            for iu in range(nu):
                for iv in range(nv):
                    u = 0.06 + 0.94 * ((iu + rng.random()) / nu)
                    v = -0.88 + 1.76 * ((iv + rng.random()) / nv)
                    size = rng.choice((1, 2, 2, 3))
                    rows.append((LEAF, li, u, v, pick_small_token(rng, size), size, PAL_GREEN, 2.0 + 1.6 * u + rng.random() * 0.9, leaf_tl(u)))
            ne = max(5, int(12 * sd))
            for sgn in (-1, 1):
                for j in range(ne):
                    u = 0.10 + 0.88 * ((j + rng.random()) / ne)
                    size = rng.choice((2, 2, 3))
                    rows.append((LEAF, li, u, sgn * 0.98, pick_small_token(rng, size), size, PAL_GREEN, 4.2 + rng.random() * 0.9, leaf_tl(u)))
            nvein = max(5, int(9 * sd))
            for j in range(nvein):
                u = 0.06 + 0.90 * ((j + rng.random()) / nvein)
                size = rng.choice((1, 2))
                rows.append((LEAF, li, u, rng.uniform(-0.06, 0.06), pick_small_token(rng, size), size, PAL_GREEN, 4.6 + rng.random() * 0.7, leaf_tl(u)))

        gl_layer, gl_phi, gl_ph, gl_wo = [], [], [], []
        outer_groups = sum(LAYER_COUNT[0:2])
        inner_groups = sum(LAYER_COUNT[2:5])
        outer_rank = inner_rank = 0
        for k in range(6):
            n_pet = LAYER_COUNT[k]
            gu = max(3, int(round(LAYER_GRID[k][0] * sd)))
            gv = max(2, int(round(LAYER_GRID[k][1] * sd)))
            ne = max(3, int(LAYER_EDGE[k] * sd) // 2)
            for i in range(n_pet):
                g = len(gl_layer)
                gl_layer.append(k)
                gl_phi.append(LAYER_PHASE[k] + 2 * math.pi * i / n_pet + rng.uniform(-0.12, 0.12))
                gl_ph.append(rng.uniform(0, 2 * math.pi))
                gl_wo.append(k * 0.28 + rng.random() * 0.25)
                if k <= 1:
                    rank = outer_rank / outer_groups
                    outer_rank += 1
                elif k <= 4:
                    rank = inner_rank / inner_groups
                    inner_rank += 1
                else:
                    rank = i / n_pet
                def launch(u, edge):
                    if k == 5: ws, we = T_SEPAL; f = 0.7 * rank + 0.3 * rng.random()
                    elif k <= 1:
                        ws, we = T_OUTER
                        if edge: f = 0.5 * rank + 0.12 * rng.random()
                        else: f = 0.38 + 0.62 * (0.7 * rank + 0.3 * rng.random())
                    else: ws, we = T_INNER; f = 0.75 * rank + 0.15 * u + 0.10 * rng.random()
                    return ws + (we - ws) * min(f, 1.0)
                def base_size(edge):
                    opts = {0: (3, 4, 4, 5, 5, 6), 1: (3, 4, 4, 5, 5), 2: (2, 3, 3, 4, 4),
                            3: (2, 2, 3, 3, 4), 4: (1, 2, 2, 3), 5: (2, 3, 3)}[k]
                    s = rng.choice(opts) + (1 if edge else 0)
                    return min(s, NSZ - 1)
                def pal_for(): return PAL_INNER if (k < 5 and rng.random() < 0.10) else LAYER_PAL[k]
                for iu in range(gu):
                    for iv in range(gv):
                        u = 0.06 + 0.94 * ((iu + rng.random()) / gu)
                        v = -0.93 + 1.86 * ((iv + rng.random()) / gv)
                        size = base_size(False)
                        tok = pick_petal_token(rng, size) if k < 5 else pick_small_token(rng, size)
                        if tok in LONG_IDS: size = min(size, 3)
                        lvl = (0.8 + 3.4 * u ** 1.3 + rng.random() * 0.7) * (0.85 if k >= 3 else 1.0)
                        rows.append((PETAL, g, u, v, tok, size, pal_for(), lvl, launch(u, False)))
                for sgn in (-1, 1):
                    for j in range(ne):
                        u = 0.12 + 0.86 * ((j + rng.random()) / ne)
                        size = base_size(True)
                        tok = pick_petal_token(rng, size) if k < 5 else pick_small_token(rng, size)
                        if tok in LONG_IDS: size = min(size, 3)
                        lvl = 3.4 + 1.4 * u + rng.random() * 0.6
                        rows.append((PETAL, g, u, sgn * 0.99, tok, size, pal_for(), lvl, launch(u, True)))

        n_c = max(30, int(100 * DENSITY))
        for k in range(n_c):
            size = rng.choice((1, 2, 2, 3))
            r = rng.random()
            pal = PAL_CENTER if r < 0.70 else (PAL_INNER if r < 0.90 else PAL_MIDDLE)
            tl = T_CENTER[0] + (T_CENTER[1] - T_CENTER[0]) * (0.85 * k / n_c + 0.15 * rng.random())
            rows.append((CENTER, 0, float(k), 0.0, pick_small_token(rng, size), size, pal, 3.4 + rng.random() * 1.6, tl))
        self.n_center = n_c

        cols = list(zip(*rows))
        N = len(rows)
        self.N = N
        self.kind = np.array(cols[0], dtype=np.int64)
        self.grp = np.array(cols[1], dtype=np.int64)
        self.U = np.array(cols[2], dtype=float)
        self.V = np.array(cols[3], dtype=float)
        self.tok = np.array(cols[4], dtype=np.int64)
        self.size = np.array(cols[5], dtype=np.int64)
        self.pal = np.array(cols[6], dtype=np.int64)
        self.lvl0 = np.array(cols[7], dtype=float)
        self.tl = np.array(cols[8], dtype=float)
        self.single = SINGLE[self.tok]

        self.gl_layer = np.array(gl_layer, dtype=np.int64)
        self.gl_phi = np.array(gl_phi)
        self.gl_ph = np.array(gl_ph)
        self.gl_wo = np.array(gl_wo)
        self.core_group = int(np.nonzero(self.gl_layer == 4)[0][0])

        self.i_stem = np.nonzero(self.kind == STEM)[0]
        self.i_leaf = np.nonzero(self.kind == LEAF)[0]
        self.i_petal = np.nonzero(self.kind == PETAL)[0]
        self.i_center = np.nonzero(self.kind == CENTER)[0]
        pg = self.grp[self.i_petal]
        pl = self.gl_layer[pg]
        self.pe_g = pg
        self.pe_W = LAYER_W[pl]
        self.pe_z0 = LAYER_Z0[pl]
        self.pe_wo = self.gl_wo[pg]

        self.dur = nrng.uniform(1.5, 2.8, N)
        self.appear = self.tl - 1.1
        pioneer = (nrng.random(N) < 0.07) & (self.kind != STEM)
        self.appear = np.where(pioneer, np.minimum(self.appear, nrng.uniform(0.2, 3.0, N)), self.appear)
        
        ist = self.i_stem
        self.sx = np.where(self.kind == STEM, HEAD_X, nrng.uniform(30, VW - 30, N))
        self.sy = np.where(self.kind == STEM, STEM_BASE_Y, nrng.uniform(30, VH - 30, N))
        self.sx[ist] = HEAD_X + nrng.normal(0, 50, ist.size)
        self.sy[ist] = STEM_BASE_Y + nrng.uniform(10, 30, ist.size)

        self.d_amp = nrng.uniform(6, 26, N)
        self.d_w1 = nrng.uniform(0.25, 0.9, N)
        self.d_w2 = nrng.uniform(0.25, 0.9, N)
        self.d_p1 = nrng.uniform(0, 2 * np.pi, N)
        self.d_p2 = nrng.uniform(0, 2 * np.pi, N)
        self.swirl = nrng.uniform(-0.35, 0.35, N)
        self.tw_w = nrng.uniform(1.2, 3.5, N)
        self.tw_ph = nrng.uniform(0, 2 * np.pi, N)
        self.rot_jit = nrng.uniform(-18, 18, N)
        self.rot_jit[ist] = nrng.uniform(-6, 6, ist.size)

        self.X = np.zeros(N); self.Y = np.zeros(N); self.Dp = np.zeros(N)
        self.Ang = np.zeros(N); self.Bump = np.zeros(N); self.PX = np.zeros(N); self.PY = np.zeros(N)

        nd = 130
        self.nd = nd
        self.du_orbit = np.arange(nd) >= nd // 2
        self.du_x = nrng.uniform(0, VW, nd); self.du_y = nrng.uniform(0, VH, nd)
        self.du_vy = nrng.uniform(5, 16, nd); self.du_amp = nrng.uniform(8, 30, nd)
        self.du_w = nrng.uniform(0.2, 0.7, nd); self.du_ph = nrng.uniform(0, 2 * np.pi, nd)
        self.du_tw = nrng.uniform(0.8, 2.6, nd); self.du_th = nrng.uniform(0, 2 * np.pi, nd)
        self.du_om = nrng.uniform(0.05, 0.16, nd) * nrng.choice((-1, 1), nd)
        self.du_r = nrng.uniform(250, 390, nd); self.du_rad = nrng.choice((1, 1, 1, 2, 2, 3), nd)
        self.du_appear = np.where(self.du_orbit, nrng.uniform(8, 20, nd), nrng.uniform(0, 5, nd))
        pal = np.array([COLOR_SPARK, COLOR_INNER, COLOR_CENTER, COLOR_MIDDLE], dtype=float)
        self.du_col = pal[nrng.choice(4, nd, p=[0.35, 0.3, 0.2, 0.15])]
        self.sparkles = []; self.spark_acc = 0.0

    def reset_time(self):
        self.sparkles = []; self.spark_acc = 0.0
        self.binary_particles = []
        self.is_destroyed = False
        self.seed = SeedOfLight()

    def trigger_explosion(self):
        if self.is_destroyed: return
        self.is_destroyed = True
        # Crear todas las partículas de golpe para que explote con el mismo volumen
        for i in self.i_petal:
            if self.lvl0[i] > 2.0:
                for _ in range(3): # 3 partículas por cada letra para mayor densidad
                    self.binary_particles.append(BinaryParticle(self.PX[i], self.PY[i], self.rng))

    def stem_point(self, h, T, tau):
        top_y = HEAD_Y + 0.12 * math.cos(tau) * UNIT
        y = STEM_BASE_Y + (top_y - STEM_BASE_Y) * h
        x = HEAD_X + STEM_BOW * np.sin(np.pi * h) + STEM_SWAY * h * h * np.sin(0.7 * T + 1.2 * h)
        return x, y

    def compute(self, T):
        ov = float(smoothstep((T - OPEN_START) / TOTAL_OPEN))
        bloom = float(smoothstep((T - OPEN_START - TOTAL_OPEN * 0.55) / (TOTAL_OPEN * 0.45 + 0.01)))
        tau = TILT_CLOSED + (TILT_OPEN - TILT_CLOSED) * ov
        ct, st = math.cos(tau), math.sin(tau)
        
        breath = math.sin(T * 1.5) * 0.02 * ov
        charge = 0.0
        if T > EXPLOSION_START:
            t_charge = min(1.0, (T - EXPLOSION_START) / (EXPLOSION_PEAK - EXPLOSION_START))
            charge = (t_charge ** 2) * 0.5
            
        scale = 1.0 + breath + charge
        unit = UNIT * scale
        cx, cy = HEAD_X + STEM_SWAY * math.sin(0.7 * T + 1.2), HEAD_Y
        
        X, Y, Dp, Ang, Bump = self.X, self.Y, self.Dp, self.Ang, self.Bump
        Bump[:] = 0.0

        i = self.i_stem
        h = self.U[i]
        sxp, syp = self.stem_point(h, T, tau)
        x1, y1 = self.stem_point(np.clip(h - 0.01, 0, 1), T, tau)
        x2, y2 = self.stem_point(np.clip(h + 0.01, 0, 1), T, tau)
        X[i] = sxp + self.V[i] * (5.0 + (1 - h) * 3.5)
        Y[i] = syp
        Dp[i] = -3.0
        Ang[i] = np.degrees(np.arctan2(-(y2 - y1), x2 - x1))
        wave_stem = ((T * 0.22) % 1.5) - 0.25
        Bump[i] = 0.45 * np.exp(-((h - wave_stem) / 0.07) ** 2) * ov

        i = self.i_leaf
        lid = self.grp[i]
        hb = LEAF_H[lid]; side = LEAF_SIDE[lid]; L = LEAF_LEN[lid]
        lift = LEAF_LIFT[lid] + 0.05 * np.sin(0.9 * T + hb * 7.0)
        bx, by = self.stem_point(hb, T, tau)
        u = self.U[i]; v = self.V[i]
        omu = 1.0 - u
        px = 2 * omu * u * (0.50 * L) + u * u * L
        py = 2 * omu * u * (0.34 * L) + u * u * (0.16 * L)
        tx = 2 * omu * (0.50 * L) + 2 * u * (0.50 * L)
        ty = 2 * omu * (0.34 * L) + 2 * u * (-0.18 * L)
        nrm = np.hypot(tx, ty)
        wl = 0.20 * L * np.sin(np.pi * np.clip(u, 1e-4, 1.0) ** 0.85) ** 0.7
        px = (px + (-ty / nrm) * v * wl) * side
        py = py + (tx / nrm) * v * wl
        tx = tx * side
        rot = side * lift
        cr, sr = np.cos(rot), np.sin(rot)
        X[i] = bx + (px * cr - py * sr) * unit
        Y[i] = by - (px * sr + py * cr) * unit
        Dp[i] = -2.5
        Ang[i] = np.degrees(np.arctan2(tx * sr + ty * cr, tx * cr - ty * sr))
        wave_leaf = ((T * 0.30 + hb * 0.5) % 1.7) - 0.3
        Bump[i] = 0.6 * np.exp(-((u - wave_leaf) / 0.12) ** 2) * ov

        lay = self.gl_layer
        open_l = smoothstep((T - OPEN_START - LAYER_DELAY) / OPEN_DUR)
        ok_g = open_l[lay]
        a0g = (LAYER_A0_CLOSED[lay] * (1 - ok_g) + LAYER_A0_OPEN[lay] * ok_g + 0.03 * ov * np.sin(1.1 * T + self.gl_ph))
        cg = LAYER_CURL_CLOSED[lay] * (1 - ok_g) + LAYER_CURL_OPEN[lay] * ok_g
        Lg = LAYER_LEN[lay] * (1 + 0.05 * ok_g)
        phig = self.gl_phi + 0.02 * ov * np.sin(0.7 * T + 1.7 * self.gl_ph)

        i = self.i_petal
        g = self.pe_g
        u = self.U[i]; v = self.V[i]
        a0, c, Lp, ok, ph = a0g[g], cg[g], Lg[g], ok_g[g], self.gl_ph[g]
        phi = phig[g]
        r0g = LAYER_R0_CLOSED[lay] * (1 - ok_g) + LAYER_R0[lay] * ok_g
        
        sx0, sy0, dep = petal_eval(u, v, a0, c, Lp, self.pe_W, r0g[g], self.pe_z0, phi, ok, ph, T, ov, ct, st, cx, cy)
        sx0 = cx + (sx0 - cx) * scale
        sy0 = cy + (sy0 - cy) * scale
        
        du = np.where(u > 0.95, -0.04, 0.04)
        sx1, sy1, _ = petal_eval(u + du, v, a0, c, Lp, self.pe_W, r0g[g], self.pe_z0, phi, ok, ph, T, ov, ct, st, cx, cy)
        sx1 = cx + (sx1 - cx) * scale
        sy1 = cy + (sy1 - cy) * scale
        
        sgn = np.sign(du)
        X[i], Y[i], Dp[i] = sx0, sy0, dep
        Ang[i] = np.degrees(np.arctan2(-(sy1 - sy0) * sgn, (sx1 - sx0) * sgn))
        wave_gate = float(smoothstep((T - OPEN_START - 2.0) / 4.0))
        wp = ((T * 0.33 + self.pe_wo) % 1.8) - 0.4
        Bump[i] = np.exp(-((u - wp) / 0.10) ** 2) * wave_gate

        i = self.i_center
        gi = self.core_group
        a0c, cc, Lc = a0g[gi], cg[gi], Lg[gi]
        cc = cc if abs(cc) > 1e-3 else 1e-3
        a_tip = a0c + cc * 0.92
        s4 = Lc / cc * (math.cos(a0c) - math.cos(a_tip))
        z4 = Lc / cc * (math.sin(a_tip) - math.sin(a0c))
        rcen = 0.85 * (s4 + float(r0g[gi])) + 0.02
        kk = self.U[i]
        rf = np.sqrt((kk + 0.5) / self.n_center)
        r = rcen * rf
        zz = z4 + 0.05 * (1 - rf ** 2)

        def proj(th):
            Xw = r * np.cos(th); Yw = r * np.sin(th)
            return cx + Xw * unit, cy - (zz * ct - Yw * st) * unit, Yw * ct + zz * st

        th = kk * GOLDEN + 0.10 * T
        a_x, a_y, a_d = proj(th)
        b_x, b_y, _ = proj(th + 0.15)
        X[i], Y[i], Dp[i] = a_x, a_y, a_d + 0.02
        Ang[i] = np.degrees(np.arctan2(-(b_y - a_y), b_x - a_x))

        e = smootherstep((T - self.tl) / self.dur)
        
        spawn_x = np.where(self.kind == STEM, HEAD_X, HEAD_X)
        spawn_y = np.where(self.kind == STEM, STEM_BASE_Y, HEAD_Y)
        
        wait_x = spawn_x + self.d_amp * np.sin(self.d_w1 * T + self.d_p1) * (1 - e)
        wait_y = spawn_y + self.d_amp * np.cos(self.d_w2 * T + self.d_p2) * (1 - e)
        
        chx, chy = X - wait_x, Y - wait_y
        sw = self.swirl * np.sin(np.pi * e)
        px = wait_x + chx * e - chy * sw
        py = wait_y + chy * e + chx * sw
        self.PX[:], self.PY[:] = px, py
        dep_eff = Dp + 3.0 * np.sin(np.pi * e)

        fade = np.clip((T - self.appear) / 0.9, 0.0, 1.0)
        lvl = (self.lvl0 + 0.50 * np.sin(self.tw_w * T + self.tw_ph)
               + 0.5 * bloom + 0.30 * bloom * math.sin(0.9 * T)
               + 1.8 * np.sin(np.pi * e) + 2.4 * Bump)
        lvl = lvl * fade
        
        if T > EXPLOSION_PEAK:
            if not self.is_destroyed:
                self.trigger_explosion()
            lvl[:] = 0.0
            
        cfac = 0.25 + 0.75 * float(smoothstep((T - OPEN_START) / 6.0))
        lvl[self.i_center] *= cfac
        return ov, bloom, px, py, dep_eff, lvl

    def draw_dust(self, scene, T, ov):
        t = T
        xu = self.du_x + self.du_amp * np.sin(self.du_w * t + self.du_ph)
        yu = (self.du_y - self.du_vy * t) % VH
        th = self.du_th + self.du_om * t
        xo = HEAD_X + self.du_r * np.cos(th)
        yo = HEAD_Y + 40 + 0.75 * self.du_r * np.sin(th) + 12 * np.sin(0.8 * t + self.du_ph)
        x = np.where(self.du_orbit, xo, xu)
        y = np.where(self.du_orbit, yo, yu)
        tw = 0.5 + 0.5 * np.sin(self.du_tw * t + self.du_ph)
        vis = np.clip((t - self.du_appear) / 2.0, 0, 1)
        k = (0.20 + 0.60 * tw) * vis
        k = np.where(self.du_orbit, k * (0.4 + 0.6 * ov), k * 0.8)
        cols = (self.du_col * k[:, None]).astype(int).tolist()
        for xi, yi, col, rad in zip(x.astype(int).tolist(), y.astype(int).tolist(), cols, self.du_rad.tolist()):
            if col[0] + col[1] + col[2] > 25:
                pygame.draw.circle(scene, col, (xi, yi), rad)

    def update_sparkles(self, dt, ov, px, py, lvl):
        if dt > 0 and not self.is_destroyed:
            self.spark_acc += dt * (0.8 + 6.0 * ov)
            cand = self.i_petal
            while self.spark_acc >= 1.0:
                self.spark_acc -= 1.0
                for _ in range(6):
                    j = int(cand[self.rng.randrange(cand.size)])
                    if lvl[j] > 3.0:
                        self.sparkles.append([px[j], py[j], 0.0, self.rng.uniform(0.7, 1.4), self.rng.uniform(4, 9)])
                        break
            for s in self.sparkles: s[2] += dt
            self.sparkles = [s for s in self.sparkles if s[2] < s[3]]

    def draw_sparkles(self, scene):
        for x, y, age, life, size in self.sparkles:
            s = math.sin(math.pi * age / life)
            col = tuple(int(c * s) for c in COLOR_SPARK)
            ln = size * (0.35 + s)
            xi, yi = int(x), int(y)
            pygame.draw.line(scene, col, (xi - ln, yi), (xi + ln, yi))
            pygame.draw.line(scene, col, (xi, yi - ln), (xi, yi + ln))
            d = ln * 0.55
            dim = tuple(c // 2 for c in col)
            pygame.draw.line(scene, dim, (xi - d, yi - d), (xi + d, yi + d))
            pygame.draw.line(scene, dim, (xi - d, yi + d), (xi + d, yi - d))

    def update_and_draw_binary_particles(self, scene, dt):
        if self.is_destroyed:
            for p in self.binary_particles:
                p.update(dt)
                p.draw(scene)
            self.binary_particles = [p for p in self.binary_particles if p.life < p.max_life]

    def render(self, scene, T, dt):
        scene.blit(self.bg_surf, (0, 0))
        
        ov, bloom, px, py, dep, lvl = self.compute(T)
        self.draw_dust(scene, T, ov)

        idx = np.nonzero(lvl >= 0.9)[0]
        order = idx[np.argsort(dep[idx], kind="stable")]
        lv = np.clip(lvl[order], 0, NLV - 0.01).astype(np.int64)
        ab = np.clip(np.rint(((self.Ang[order] + self.rot_jit[order] + 90.0) % 180.0 - 90.0) / ANG_STEP)
                     .astype(np.int64) + ANG_ZERO, 0, NA - 1)
        ab = np.where(self.single[order], ANG_ZERO, ab)
        keys = ((((self.tok[order] * NSZ + self.size[order]) * NPAL + self.pal[order]) * NLV + lv) * NA + ab).tolist()
        xs = np.rint(px[order]).astype(np.int64).tolist()
        ys = np.rint(py[order]).astype(np.int64).tolist()

        gl = self.glyphs
        cache_get = gl.cache.get
        budget = 220
        batch = []
        for k, x, y in zip(keys, xs, ys):
            s = cache_get(k)
            if s is None:
                if budget <= 0: continue
                budget -= 1
                s = gl.make(k)
            batch.append((s, (x - (s.get_width() >> 1), y - (s.get_height() >> 1))))
        if hasattr(scene, "fblits"):
            scene.fblits(batch)
        else:
            scene.blits(batch, False)

        self.update_sparkles(dt, ov, px, py, lvl)
        self.draw_sparkles(scene)
        
        self.update_and_draw_binary_particles(scene, dt)
        
        self.seed.update(T, dt)
        self.seed.update_particles(dt)
        self.seed.draw(scene, T)
        
        apply_glow(scene, GLOW * (0.55 + 0.45 * ov) * (0.85 + 0.15 * bloom))

        a = float(smoothstep((T - T_TEXT) / 3.0))
        if a > 0.003 and not self.is_destroyed:
            self.text_surf.set_alpha(int(255 * a))
            scene.blit(self.text_surf, ((VW - self.text_surf.get_width()) // 2, 752))

_glow_state = {"frame": 0, "surf": None}

def apply_glow(scene, strength):
    if strength <= 0.02: return
    st = _glow_state
    if st["surf"] is None or st["frame"] % 2 == 0:
        small = pygame.transform.smoothscale(scene, (VW // 5, VH // 5))
        tiny = pygame.transform.smoothscale(small, (VW // 16, VH // 16))
        wide = pygame.transform.smoothscale(tiny, small.get_size())
        k = int(min(255, 255 * 0.40 * strength))
        small.fill((k, k, k), special_flags=pygame.BLEND_RGB_MULT)
        k2 = int(min(255, 255 * 0.60 * strength))
        wide.fill((k2, k2, k2), special_flags=pygame.BLEND_RGB_MULT)
        small.blit(wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        wide2 = wide.copy()
        small.blit(wide2, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        st["surf"] = pygame.transform.smoothscale(small, (VW, VH))
    st["frame"] += 1
    scene.blit(st["surf"], (0, 0), special_flags=pygame.BLEND_RGB_ADD)

def present(scene, screen):
    ww, wh = screen.get_size()
    if (ww, wh) == (VW, VH):
        screen.blit(scene, (0, 0))
        return
    k = min(ww / VW, wh / VH)
    tw, th = max(1, int(VW * k)), max(1, int(VH * k))
    screen.fill((0, 0, 0))
    screen.blit(pygame.transform.smoothscale(scene, (tw, th)), ((ww - tw) // 2, (wh - th) // 2))

def main():
    pygame.init()
    pygame.display.set_caption("Rosa Binaria - Vuelta a lo Clásico")
    pygame.display.set_mode(WINDOW_SIZE, pygame.RESIZABLE)
    clock = pygame.time.Clock()
    scene = pygame.Surface((VW, VH)).convert()
    world = World()

    T = 0.0
    paused = False
    running = True
    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE: running = False
                elif event.key == pygame.K_SPACE:
                    T = 0.0
                    world.reset_time()
                elif event.key == pygame.K_r:
                    world.build()
                    T = 0.0
                elif event.key == pygame.K_p:
                    paused = not paused
        
        step = 0.0 if paused else dt * SPEED
        T += step
        
        if T > RESET_TIME:
            T = 0.0
            world.reset_time()
            
        world.render(scene, T, step)
        present(scene, pygame.display.get_surface())
        pygame.display.flip()

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()