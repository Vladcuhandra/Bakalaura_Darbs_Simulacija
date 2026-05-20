import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.widgets import Button
import random
import time

# ============================================================================
# ATSLEDZAM MATPLOTLIB DEFAULT KEYMAP (s=save, r=home utt.)
matplotlib.rcParams['keymap.save'] = []
matplotlib.rcParams['keymap.home'] = []
matplotlib.rcParams['keymap.back'] = []
matplotlib.rcParams['keymap.forward'] = []
matplotlib.rcParams['keymap.pan'] = []
matplotlib.rcParams['keymap.zoom'] = []
matplotlib.rcParams['keymap.grid'] = []
matplotlib.rcParams['keymap.grid_minor'] = []
matplotlib.rcParams['keymap.xscale'] = []
matplotlib.rcParams['keymap.yscale'] = []
matplotlib.rcParams['keymap.fullscreen'] = []
matplotlib.rcParams['keymap.quit'] = ['ctrl+w', 'cmd+w']

# ============================================================================
# KONFIGURACIJA - VARI MAINIT SOS PARAMETRUS!

ROAD_LENGTH   = 400.0
ROAD_WIDTH    = 7.0
OUTER_DIST    = 15.0
INNER_DIST    = 5.0
FOREST_WIDTH  = 25.0

FPS           = 30
ANIM_SPEED    = 3.0

SPAWN_DELAY   = 1.5
MAX_ANIMALS   = 6

CURVE_AMPLITUDE = 25.0
CURVE_FREQ      = 1.5

N_TREES         = 100

ANIMAL_TYPES = {
    'Stirna':    {'speed': (1.4, 5.6), 'size': 1.0, 'color': '#A0522D', 'marker': 'o'},
    'Briedis':   {'speed': (2.8, 9.7), 'size': 2.0, 'color': '#556B2F', 'marker': 's'},
    'Meza cuka': {'speed': (1.4, 4.2), 'size': 1.5, 'color': '#778899', 'marker': 'D'},
    'Lapsa':     {'speed': (0.8, 3.3), 'size': 0.5, 'color': '#FF8C00', 'marker': '^'},
}


# ============================================================================
# CELA GEOMETRIJA

def road_centerline_y(x, is_curved):
    if not is_curved:
        return 0.0
    return CURVE_AMPLITUDE * np.sin(2 * np.pi * CURVE_FREQ * x / ROAD_LENGTH)


# ============================================================================
# DZIVNIEKS

class Animal:
    def __init__(self, atype, sensor_spacing=100, is_curved=False):
        self.atype = atype
        cfg = ANIMAL_TYPES[atype]
        self.color  = cfg['color']
        self.marker = cfg['marker']
        self.size   = cfg['size']

        vmin, vmax = cfg['speed']
        self.speed = np.random.uniform(vmin, vmax)

        self.side = random.choice(['left', 'right'])
        sign = -1 if self.side == 'left' else 1

        x_start = np.random.uniform(30, ROAD_LENGTH - 30)
        center_y_start = road_centerline_y(x_start, is_curved)
        forest_offset = sign * (ROAD_WIDTH/2 + OUTER_DIST + np.random.uniform(5, 18))
        y_forest = center_y_start + forest_offset

        x_end = x_start + np.random.uniform(-30, 30)
        x_end = np.clip(x_end, 30, ROAD_LENGTH - 30)
        center_y_end = road_centerline_y(x_end, is_curved)
        y_road = center_y_end + sign * np.random.uniform(-2, 2)

        n = 200
        noise_x = np.random.normal(0, 0.3, n)
        noise_y = np.random.normal(0, 0.15, n)
        self.traj_x = np.linspace(x_start, x_end, n) + noise_x
        self.traj_y = np.linspace(y_forest, y_road, n) + noise_y

        dist = np.hypot(x_end - x_start, y_road - y_forest)
        self.duration = dist / self.speed

        self.t = 0.0
        self.idx = 0
        self.prev_idx = 0
        self.alive = True
        self.reached_road = False
        self.x = self.traj_x[0]
        self.y = self.traj_y[0]

        self.l1_triggered = False
        self.l2_triggered = False
        self.warning = False
        self.l1_pos = None
        self.l2_pos = None

        self.sign = sign
        self.is_curved = is_curved

    def update(self, dt):
        if not self.alive:
            return

        self.t += dt * ANIM_SPEED
        self.prev_idx = self.idx

        if self.duration > 0:
            progress = min(self.t / self.duration, 1.0)
            self.idx = int(progress * (len(self.traj_x) - 1))

        self.x = self.traj_x[self.idx]
        self.y = self.traj_y[self.idx]

        self._check_sensors()

        center_y = road_centerline_y(self.x, self.is_curved)
        if abs(self.y - center_y) < ROAD_WIDTH/2 + 0.5:
            self.reached_road = True

        if self.t >= self.duration:
            self.alive = False

    def _check_sensors(self):
        if self.idx <= self.prev_idx:
            return

        start = max(0, self.prev_idx)
        end = min(len(self.traj_x) - 1, self.idx)

        for i in range(start, end):
            x1, y1 = self.traj_x[i], self.traj_y[i]
            x2, y2 = self.traj_x[i+1], self.traj_y[i+1]

            if not self.l1_triggered:
                cy1 = road_centerline_y(x1, self.is_curved)
                cy2 = road_centerline_y(x2, self.is_curved)
                yl1_1 = cy1 + self.sign * (ROAD_WIDTH/2 + OUTER_DIST)
                yl1_2 = cy2 + self.sign * (ROAD_WIDTH/2 + OUTER_DIST)
                if (y1 - yl1_1) * (y2 - yl1_2) <= 0 and not (y1 == y2 == yl1_1):
                    self.l1_triggered = True
                    self.l1_pos = ((x1+x2)/2, (yl1_1+yl1_2)/2)

            if self.l1_triggered and not self.l2_triggered:
                cy1 = road_centerline_y(x1, self.is_curved)
                cy2 = road_centerline_y(x2, self.is_curved)
                yl2_1 = cy1 + self.sign * (ROAD_WIDTH/2 + INNER_DIST)
                yl2_2 = cy2 + self.sign * (ROAD_WIDTH/2 + INNER_DIST)
                if (y1 - yl2_1) * (y2 - yl2_2) <= 0 and not (y1 == y2 == yl2_1):
                    self.l2_triggered = True
                    self.l2_pos = ((x1+x2)/2, (yl2_1+yl2_2)/2)
                    self.warning = True

    def get_trail(self, n_points=40):
        end = self.idx + 1
        start = max(0, end - n_points)
        return self.traj_x[start:end], self.traj_y[start:end]


# ============================================================================
# SIMULACIJAS STAVOKLIS

class SimulationState:
    def __init__(self):
        self.paused = False
        self.animal_type = 'Stirna'
        self.sensor_spacing = 100
        self.is_curved = False
        self.animals = []
        self.warning_flash = 0.0

        self.total = 0
        self.detected = 0
        self.false_alarms = 0
        self.missed = 0
        self.next_animal_timer = 0.0

        self.message = ""
        self.message_time = 0.0

        self.tree_positions = []
        self.regenerate_trees()

    def regenerate_trees(self):
        rng = np.random.RandomState(42)
        self.tree_positions = []
        for _ in range(N_TREES):
            tx = rng.uniform(5, ROAD_LENGTH - 5)
            cy_at_tx = road_centerline_y(tx, self.is_curved)
            side = rng.choice([-1, 1])
            ty_offset = rng.uniform(ROAD_WIDTH/2 + OUTER_DIST + 3,
                                     ROAD_WIDTH/2 + OUTER_DIST + FOREST_WIDTH)
            ty = cy_at_tx + side * ty_offset
            tsize = rng.uniform(7, 13)
            self.tree_positions.append((tx, ty, tsize))

    def show_message(self, msg):
        self.message = msg
        self.message_time = time.time()

    def spawn_animal(self):
        if len(self.animals) >= MAX_ANIMALS:
            return False
        a = Animal(self.animal_type,
                   sensor_spacing=self.sensor_spacing,
                   is_curved=self.is_curved)
        self.animals.append(a)
        return True

    def update(self, dt):
        if self.paused:
            return

        for a in self.animals:
            a.update(dt)

        finished = [a for a in self.animals if not a.alive]
        for a in finished:
            self.total += 1
            if a.warning and a.reached_road:
                self.detected += 1
            elif a.warning and not a.reached_road:
                self.false_alarms += 1
            elif not a.warning and a.reached_road:
                self.missed += 1

        self.animals = [a for a in self.animals if a.alive]

        any_warning = any(a.warning for a in self.animals)
        if any_warning:
            self.warning_flash += dt * 8
        else:
            self.warning_flash = 0

        self.next_animal_timer += dt
        if self.next_animal_timer >= SPAWN_DELAY:
            self.next_animal_timer = 0
            self.spawn_animal()

    def reset_stats(self):
        self.total = 0
        self.detected = 0
        self.false_alarms = 0
        self.missed = 0


# ============================================================================
# DARBIBAS

def action_pause(state):
    state.paused = not state.paused
    state.show_message("PAUZE" if state.paused else "TURPINA")

def action_restart(state):
    state.animals.clear()
    state.reset_stats()
    state.next_animal_timer = 0
    state.spawn_animal()
    state.show_message("RESTARTETS")

def action_new_animal(state):
    success = state.spawn_animal()
    state.show_message("JAUNS DZIVNIEKS" if success else f"MAX SASNIEGTS ({MAX_ANIMALS})")

def action_set_animal(state, atype):
    state.animal_type = atype
    state.show_message(atype.upper())

def action_toggle_road(state):
    state.is_curved = not state.is_curved
    state.regenerate_trees()
    state.animals.clear()
    state.spawn_animal()
    state.show_message("LIKUMAINS" if state.is_curved else "TAISNS")

def action_change_spacing(state, delta):
    new_spacing = state.sensor_spacing + delta
    state.sensor_spacing = max(50, min(250, new_spacing))
    state.show_message(f"SENSORU ATT.: {state.sensor_spacing}m")

def action_stress_test(state):
    """Stresa tests - rada uzreiz daudz dzivnieku, lai redzetu sistemas robezas"""
    # Ignorēsim MAX_ANIMALS limit uz so reizi - rada 20 dzivniekus
    n_stress = 20
    animal_types_list = ['Stirna', 'Briedis', 'Meza cuka', 'Lapsa']
    for _ in range(n_stress):
        atype = random.choice(animal_types_list)
        a = Animal(atype,
                   sensor_spacing=state.sensor_spacing,
                   is_curved=state.is_curved)
        state.animals.append(a)
    state.show_message(f"STRESA TESTS! {n_stress} DZIVNIEKI")


# ============================================================================
# VIZUALIZACIJA

def setup_figure():
    fig = plt.figure(figsize=(17, 9), facecolor='#1a1a2e')
    fig.canvas.manager.set_window_title('Sensoru Barjeru Sistēmas Animācija')
    # Galvena animacija - pa kreisi un pa augšu
    ax_main   = fig.add_axes([0.02, 0.32, 0.72, 0.65])
    # Statistika - pa labi augša
    ax_stats  = fig.add_axes([0.76, 0.55, 0.22, 0.42])
    # Pogu panelis - pa labi apaksā
    ax_btn    = fig.add_axes([0.76, 0.02, 0.22, 0.50])
    # Pogu rinda zemak no animacijas
    return fig, ax_main, ax_stats, ax_btn


def draw_road(ax, state):
    ax.clear()
    L = ROAD_LENGTH
    R = ROAD_WIDTH / 2

    n_points = 300
    xs_road = np.linspace(0, L, n_points)
    ys_center = np.array([road_centerline_y(x, state.is_curved) for x in xs_road])

    ys_top = ys_center + R
    ys_bot = ys_center - R

    ax.set_facecolor('#1a3a0a')

    ax.fill_between(xs_road, ys_bot, ys_top, color='#3a3a3a', zorder=3)
    ax.fill_between(xs_road, ys_top, ys_top + 1.5, color='#2d5a1b', zorder=3)
    ax.fill_between(xs_road, ys_bot - 1.5, ys_bot, color='#2d5a1b', zorder=3)

    ax.plot(xs_road, ys_center, '--', color='white', linewidth=1.2,
            alpha=0.5, dashes=(10, 12), zorder=4)
    ax.plot(xs_road, ys_top, '-', color='white', linewidth=1.5, alpha=0.7, zorder=4)
    ax.plot(xs_road, ys_bot, '-', color='white', linewidth=1.5, alpha=0.7, zorder=4)

    n_sensors = int(L / state.sensor_spacing) + 1
    any_warning = any(a.warning for a in state.animals)
    flash = abs(np.sin(state.warning_flash)) if any_warning else 0

    for i in range(n_sensors - 1):
        x0 = i * state.sensor_spacing
        x1 = (i + 1) * state.sensor_spacing
        if x1 > L:
            x1 = L

        seg_xs = np.linspace(x0, x1, 20)
        seg_centers = np.array([road_centerline_y(x, state.is_curved) for x in seg_xs])

        for sign in [-1, 1]:
            ys_l1 = seg_centers + sign * (R + OUTER_DIST)
            ax.plot(seg_xs, ys_l1, '-', color='#ff2222',
                    linewidth=2.5, alpha=0.7 + flash*0.3, zorder=5)
            ax.plot(x0, ys_l1[0], 's', color='#888888', markersize=6, zorder=6)
            if i == n_sensors - 2:
                ax.plot(x1, ys_l1[-1], 's', color='#888888', markersize=6, zorder=6)

        for sign in [-1, 1]:
            ys_l2 = seg_centers + sign * (R + INNER_DIST)
            ax.plot(seg_xs, ys_l2, '-', color='#ff8800',
                    linewidth=2, alpha=0.6, zorder=5)
            ax.plot(x0, ys_l2[0], 's', color='#888888', markersize=5, zorder=6)
            if i == n_sensors - 2:
                ax.plot(x1, ys_l2[-1], 's', color='#888888', markersize=5, zorder=6)

    if any_warning and flash > 0.3:
        for i in range(0, n_sensors):
            x_led = i * state.sensor_spacing
            if x_led > L:
                continue
            cy = road_centerline_y(x_led, state.is_curved)
            for offset in [-R - 0.5, R + 0.5]:
                ax.plot(x_led, cy + offset, 'o',
                        color='#ff0000',
                        markersize=15 * flash,
                        alpha=flash, zorder=7,
                        markeredgecolor='#ffaaaa', markeredgewidth=1.5)

    if any_warning:
        max_y = ys_top.max() + OUTER_DIST + 5
        ax.text(L/2, max_y,
                '⚠  BRIDINAJUMS! DZIVNIEKS TUVOJAS CELAM  ⚠',
                ha='center', va='center',
                fontsize=14, fontweight='bold',
                color='#ff0000' if flash > 0.5 else '#ff8888',
                bbox=dict(boxstyle='round,pad=0.5',
                          facecolor='#1a1a2e',
                          edgecolor='#ff0000', linewidth=2,
                          alpha=0.95),
                zorder=10)

    for tx, ty, tsize in state.tree_positions:
        ax.plot(tx, ty, '^', color='#1a5c0a',
                markersize=tsize, alpha=0.7, zorder=2)

    if state.message and (time.time() - state.message_time) < 2.0:
        alpha = max(0, 1.0 - (time.time() - state.message_time) / 2.0)
        ax.text(L/2, 0,
                state.message,
                ha='center', va='center',
                fontsize=22, fontweight='bold',
                color='#ffff44', alpha=alpha,
                bbox=dict(boxstyle='round,pad=0.8',
                          facecolor='#1a1a2e',
                          edgecolor='#ffff44', linewidth=3,
                          alpha=alpha * 0.9),
                zorder=20)


def draw_animals(ax, state):
    for a in state.animals:
        tx, ty = a.get_trail(n_points=50)
        if len(tx) > 1:
            trail_color = '#ff0000' if a.warning else a.color
            alpha_vals = np.linspace(0.1, 0.85, len(tx))
            for i in range(len(tx)-1):
                ax.plot([tx[i], tx[i+1]], [ty[i], ty[i+1]],
                        '-', color=trail_color,
                        alpha=alpha_vals[i],
                        linewidth=2.5 if a.warning else 1.5,
                        zorder=8)

        marker_color = '#ff0000' if a.warning else a.color
        ax.plot(a.x, a.y, a.marker,
                color=marker_color,
                markersize=12 if a.warning else 9,
                markeredgecolor='white',
                markeredgewidth=1, zorder=9)

        ax.text(a.x + 3, a.y + 3, a.atype,
                fontsize=8, color='white',
                fontweight='bold', zorder=9,
                bbox=dict(boxstyle='round,pad=0.2',
                          facecolor='#000000', alpha=0.5,
                          edgecolor='none'))

        if a.l1_triggered and a.l1_pos is not None:
            ax.plot(a.l1_pos[0], a.l1_pos[1], 'X',
                    color='#ff2222', markersize=18,
                    markeredgewidth=3, zorder=10)
        if a.l2_triggered and a.l2_pos is not None:
            ax.plot(a.l2_pos[0], a.l2_pos[1], 'X',
                    color='#ff8800', markersize=18,
                    markeredgewidth=3, zorder=10)


def draw_stats(ax, state):
    ax.clear()
    ax.set_facecolor('#0d1117')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.5, 0.97, 'STATISTIKA', ha='center', va='top',
            fontsize=12, fontweight='bold', color='white',
            transform=ax.transAxes)

    total = state.total
    det_pct  = (state.detected / total * 100) if total > 0 else 0
    fa_pct   = (state.false_alarms / total * 100) if total > 0 else 0
    miss_pct = (state.missed / total * 100) if total > 0 else 0

    lines = [
        ('Kopā simulēti:', f'{total}', 'white'),
        ('', '', 'white'),
        ('Noteikti:', f'{state.detected} ({det_pct:.1f}%)', '#00ff88'),
        ('Viltus trauksme:', f'{state.false_alarms} ({fa_pct:.1f}%)', '#ffaa00'),
        ('Palaisti garām:', f'{state.missed} ({miss_pct:.1f}%)', '#ff4444'),
        ('', '', 'white'),
        ('Aktīvi:', f'{len(state.animals)} / {MAX_ANIMALS}', '#88aaff'),
        ('', '', 'white'),
        ('Sensoru att.:', f'{state.sensor_spacing} m', '#cccccc'),
        ('Ceļš:', 'Līkumains' if state.is_curved else 'Taisns', '#cccccc'),
        ('Dzīvnieks:', state.animal_type, ANIMAL_TYPES[state.animal_type]['color']),
    ]

    y_pos = 0.88
    for label, value, color in lines:
        if label:
            ax.text(0.05, y_pos, label, ha='left', va='top',
                    fontsize=8.5, color='#999999', transform=ax.transAxes)
            ax.text(0.98, y_pos, value, ha='right', va='top',
                    fontsize=8.5, color=color, fontweight='bold',
                    transform=ax.transAxes)
        y_pos -= 0.075

    if total > 0:
        y_bar = 0.08
        ax.text(0.5, y_bar + 0.05, f'Detekcija: {det_pct:.1f}%',
                ha='center', fontsize=9, color='white',
                transform=ax.transAxes)
        ax.add_patch(patches.FancyBboxPatch(
            (0.05, y_bar - 0.02), 0.90, 0.055,
            boxstyle='round,pad=0.01',
            facecolor='#333333', edgecolor='#555555',
            transform=ax.transAxes, zorder=5))
        bar_w = 0.90 * (det_pct / 100)
        bar_color = '#00ff88' if det_pct >= 85 else '#ffaa00' if det_pct >= 70 else '#ff4444'
        ax.add_patch(patches.FancyBboxPatch(
            (0.05, y_bar - 0.02), bar_w, 0.055,
            boxstyle='round,pad=0.01',
            facecolor=bar_color,
            transform=ax.transAxes, zorder=6))


# ============================================================================
# GALVENA FUNKCIJA

def main():
    state = SimulationState()
    state.spawn_animal()

    fig, ax_main, ax_stats, ax_btn = setup_figure()

    # ===== POGU PANELIS =====
    ax_btn.set_facecolor('#0d1117')
    ax_btn.set_xlim(0, 1)
    ax_btn.set_ylim(0, 1)
    ax_btn.axis('off')
    ax_btn.text(0.5, 0.97, 'VADIBA', ha='center', va='top',
                 fontsize=12, fontweight='bold', color='white',
                 transform=ax_btn.transAxes)

    # Pogu pozicijas (visa logā - normalizētas koordinatas)
    btn_left = 0.77
    btn_w = 0.10
    btn_h = 0.05
    btn_gap_x = 0.01
    btn_gap_y = 0.012

    btns = []
    btn_axes = []  # Saglabājam, lai tas tiktu garbage collected

    def make_button(x, y, w, h, label, color, action, hover_color='#3a4a8a'):
        ax_b = fig.add_axes([x, y, w, h])
        btn_axes.append(ax_b)
        b = Button(ax_b, label, color=color, hovercolor=hover_color)
        b.label.set_fontsize(8.5)
        b.label.set_fontweight('bold')
        b.label.set_color('white')
        b.on_clicked(lambda evt: action())
        btns.append(b)
        return b

    # 1. rinda - galvenas darbības (PAUZE, RESTARTET, JAUNS)
    y = 0.46
    make_button(btn_left, y, btn_w*2 + btn_gap_x, btn_h,
                '⏸  PAUZE',
                '#2a4a2a',
                lambda: action_pause(state))

    y -= btn_h + btn_gap_y
    make_button(btn_left, y, btn_w + btn_gap_x/2, btn_h,
                '↻  RESTARTET',
                '#4a2a4a',
                lambda: action_restart(state))
    make_button(btn_left + btn_w + btn_gap_x, y, btn_w - btn_gap_x/2, btn_h,
                '+ DZIVNIEKS',
                '#2a4a4a',
                lambda: action_new_animal(state))

    # 2. rinda - dzivnieku tipi
    y -= btn_h + btn_gap_y * 2
    ax_btn.text(0.05, (y + btn_h - 0.02 - 0.02) / 0.50, 'Dzivnieka tips:',
                fontsize=8, color='#aaaaaa', transform=ax_btn.transAxes)
    y -= btn_gap_y
    bw_small = (btn_w * 2 + btn_gap_x - btn_gap_x) / 2
    make_button(btn_left, y, bw_small, btn_h, 'STIRNA',
                '#5a3a1a', lambda: action_set_animal(state, 'Stirna'))
    make_button(btn_left + bw_small + btn_gap_x, y, bw_small, btn_h, 'BRIEDIS',
                '#3a4a1a', lambda: action_set_animal(state, 'Briedis'))
    y -= btn_h + btn_gap_y
    make_button(btn_left, y, bw_small, btn_h, 'MEZA CUKA',
                '#3a3a3a', lambda: action_set_animal(state, 'Meza cuka'))
    make_button(btn_left + bw_small + btn_gap_x, y, bw_small, btn_h, 'LAPSA',
                '#5a3a0a', lambda: action_set_animal(state, 'Lapsa'))

    # 3. rinda - cela tips
    y -= btn_h + btn_gap_y * 2
    make_button(btn_left, y, btn_w*2 + btn_gap_x, btn_h,
                '↪  MAINIT CELU (Taisns ↔ Likumains)',
                '#1a3a5a',
                lambda: action_toggle_road(state))

    # 4. rinda - sensoru attalums
    y -= btn_h + btn_gap_y
    make_button(btn_left, y, bw_small, btn_h, '−  SENSORI',
                '#3a2a1a', lambda: action_change_spacing(state, -50))
    make_button(btn_left + bw_small + btn_gap_x, y, bw_small, btn_h, '+  SENSORI',
                '#3a2a1a', lambda: action_change_spacing(state, +50))

    # 5. rinda - STRESA TESTS (sarkans)
    y -= btn_h + btn_gap_y * 2
    make_button(btn_left, y, btn_w*2 + btn_gap_x, btn_h,
                '🔥  STRESA TESTS (20 dzivnieki)',
                '#7a1a1a',
                lambda: action_stress_test(state),
                hover_color='#aa2a2a')

    # === Galvenais animacijas cikls ===
    last_time = [time.time()]

    def update_frame(frame):
        if not state.paused:
            now = time.time()
            dt = min(now - last_time[0], 0.1)
            last_time[0] = now
            state.update(dt)

        draw_road(ax_main, state)
        draw_animals(ax_main, state)

        ax_main.set_xlim(-10, ROAD_LENGTH + 10)
        if state.is_curved:
            y_lim = CURVE_AMPLITUDE + ROAD_WIDTH/2 + OUTER_DIST + FOREST_WIDTH + 5
        else:
            y_lim = ROAD_WIDTH/2 + OUTER_DIST + FOREST_WIDTH + 5
        ax_main.set_ylim(-y_lim, y_lim)
        ax_main.set_aspect('equal')
        ax_main.set_xlabel('X (m) — ceļa garums', color='white', fontsize=10)
        ax_main.set_ylabel('Y (m)', color='white', fontsize=10)
        ax_main.tick_params(colors='white')
        for spine in ax_main.spines.values():
            spine.set_edgecolor('#444444')

        status = '⏸ PAUZE' if state.paused else '▶ DARBOJAS'
        ax_main.set_title(
            f'Sensoru Barjeru Sistēma  |  {status}  |  '
            f'Ceļš: {"Līkumains" if state.is_curved else "Taisns"}  |  '
            f'Sensoru attālums: {state.sensor_spacing}m  |  '
            f'Dzīvnieks: {state.animal_type}',
            color='white', fontsize=10, pad=8)

        draw_stats(ax_stats, state)
        fig.patch.set_facecolor('#1a1a2e')

    # === Klaviaturas pogas (papildus pie pogu kliķēšanas) ===
    def on_key(event):
        if event.key:
            print(f"[Pogas] '{event.key}'")
        key = (event.key or '').lower()
        if key == ' ':
            action_pause(state)
            last_time[0] = time.time()
        elif key == 'r':
            action_restart(state)
        elif key == 'n':
            action_new_animal(state)
        elif key == '1':
            action_set_animal(state, 'Stirna')
        elif key == '2':
            action_set_animal(state, 'Briedis')
        elif key == '3':
            action_set_animal(state, 'Meza cuka')
        elif key == '4':
            action_set_animal(state, 'Lapsa')
        elif key == 's':
            action_toggle_road(state)
        elif key in ('+', '='):
            action_change_spacing(state, +50)
        elif key == '-':
            action_change_spacing(state, -50)
        elif key == 't':
            action_stress_test(state)
        elif key == 'q':
            plt.close('all')

    fig.canvas.mpl_connect('key_press_event', on_key)

    ani = animation.FuncAnimation(
        fig, update_frame,
        interval=1000 // FPS,
        cache_frame_data=False
    )

    print("=" * 60)
    print("SENSORU BARJERU SISTĒMAS ANIMĀCIJA (v4)")
    print("=" * 60)
    print()
    print("✅ Tagad var:")
    print("   - Klikšķēt uz POGU panel labajā pusē (drošāk)")
    print("   - Lietot klaviatūras pogas (vispirms klikšķini logu)")
    print()
    print("=" * 60)

    plt.show()


if __name__ == '__main__':
    main()
