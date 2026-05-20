import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import random
import os

# Reproducible results
np.random.seed(42)
random.seed(42)

# ============================================================================
# 1. KONFIGURACIJA UN PARAMETRI

@dataclass
class RoadConfig:
    """Cela posma konfiguracija"""
    length: float = 400.0          # Cela posma garums (m)
    road_width: float = 7.0        # Brauktuves platums (m)
    is_curved: bool = False        # Likumains posms?
    curve_radius: float = 200.0    # Likuma radiuss (m), ja ir likums

@dataclass
class SensorConfig:
    """Sensoru konfiguracija"""
    spacing: float = 100.0         # Attalums starp sensoriem (m)
    outer_distance: float = 15.0   # Arejas barjeras attalums no celas malas (m)
    inner_distance: float = 5.0    # Ieksejas barjeras attalums no celas malas (m)
    min_object_size: float = 0.2   # Min. objekta izmers detekcijai (m)
    detection_range: float = 100.0 # Sensora maks. darbibas attalums (m)

@dataclass
class AnimalConfig:
    """Dzivnieka tipa parametri"""
    name: str
    speed_min: float  # m/s
    speed_max: float  # m/s
    body_size: float  # m

ANIMAL_TYPES = {
    'stirna':   AnimalConfig('Stirna',    1.4, 5.6, 1.0),
    'meza_cuka':AnimalConfig('Meza cuka', 1.4, 4.2, 1.5),
    'briedis':  AnimalConfig('Briedis',   2.8, 9.7, 2.0),
    'lapsa':    AnimalConfig('Lapsa',     0.8, 3.3, 0.5),
}

@dataclass
class VehicleConfig:
    """Transportlidzekla parametri"""
    speed_kmh: float = 90.0           # Atrums (km/h)
    reaction_time: float = 1.2        # Vaditaja reakcijas laiks (s)
    deceleration: float = 7.5         # Bremzesanas palielinajums (m/s^2)

    @property
    def speed_ms(self) -> float:
        return self.speed_kmh / 3.6

    @property
    def stopping_distance(self) -> float:
        v = self.speed_ms
        return v * self.reaction_time + (v ** 2) / (2 * self.deceleration)


# ============================================================================
# 2. GEOMETRISKAS PALIGFUNKCIJAS

def line_segment_intersect(p1, p2, p3, p4) -> bool:
    """Parbauda, vai divi linijveida segmenti krustojas.
    p1-p2 = pirmais segments, p3-p4 = otrais segments"""
    def ccw(A, B, C):
        return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4) and
            ccw(p1, p2, p3) != ccw(p1, p2, p4))

def intersection_point(p1, p2, p3, p4) -> Optional[Tuple[float, float]]:
    """Atrod krustosanas punktu starp diviem segmentiem (ja eksiste)"""
    x1, y1 = p1; x2, y2 = p2
    x3, y3 = p3; x4, y4 = p4
    denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
    if abs(denom) < 1e-9:
        return None
    t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
    u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom
    if 0 <= t <= 1 and 0 <= u <= 1:
        return (x1 + t*(x2-x1), y1 + t*(y2-y1))
    return None


# ============================================================================
# 3. SENSORU SISTEMAS MODELIS

class SensorBarrier:
    """Viens sensora segments (no viena stabina lidz nakamajam)"""
    def __init__(self, x_start, x_end, y, side, level, sensor_id):
        self.x_start = x_start
        self.x_end = x_end
        self.y = y                  # Y koordinata (attalums no celas centra)
        self.side = side            # 'left' vai 'right'
        self.level = level          # 'L1' (arejais) vai 'L2' (iekseja)
        self.id = sensor_id

    def get_segment(self):
        """Atgriez sensora segmenta galapunktus"""
        return ((self.x_start, self.y), (self.x_end, self.y))


class SensorSystem:
    """Visa sensoru sistema viena cela posma"""
    def __init__(self, road: RoadConfig, sensor: SensorConfig, two_level: bool = True):
        self.road = road
        self.sensor = sensor
        self.two_level = two_level
        self.sensors: List[SensorBarrier] = []
        self._build_sensors()

    def _build_sensors(self):
        """Izveido visus sensorus uz cela posma"""
        spacing = self.sensor.spacing
        n_sensors = int(self.road.length / spacing) + 1

        # Y koordinatas: arejais limens = +/- (road_width/2 + outer_distance)
        #                iekseja limens = +/- (road_width/2 + inner_distance)
        y_outer = self.road.road_width / 2 + self.sensor.outer_distance
        y_inner = self.road.road_width / 2 + self.sensor.inner_distance

        sensor_id = 0
        for i in range(n_sensors - 1):
            x_start = i * spacing
            x_end = (i + 1) * spacing

            # Kreisa puse (negative Y)
            self.sensors.append(SensorBarrier(x_start, x_end, -y_outer, 'left', 'L1', sensor_id)); sensor_id += 1
            if self.two_level:
                self.sensors.append(SensorBarrier(x_start, x_end, -y_inner, 'left', 'L2', sensor_id)); sensor_id += 1

            # Laba puse (positive Y)
            self.sensors.append(SensorBarrier(x_start, x_end, y_outer, 'right', 'L1', sensor_id)); sensor_id += 1
            if self.two_level:
                self.sensors.append(SensorBarrier(x_start, x_end, y_inner, 'right', 'L2', sensor_id)); sensor_id += 1

    def detect_crossing(self, animal_path: List[Tuple[float, float]],
                        animal_size: float, times: List[float]) -> List[dict]:
        """Atrod, kuras sensoru barjeras dzivnieks skerso un kada secibā.
        Atgriez sarakstu ar notikumiem: {'time': t, 'sensor_id': id, 'side': s, 'level': l}"""
        events = []

        # Filtrs: ja dzivnieka izmers ir mazaks par sliekni, sensors var nepamanit
        # Mazi dzivnieki (lapsa 0.5m vs slieksnis 0.2m) vēl tiek manīti, bet ar mazāku ticamību
        size_detection_prob = min(1.0, animal_size / (self.sensor.min_object_size * 2))

        # Sensoru attalumi rada lielaku akli zonu lielakos attalumos
        # Pie 50m attaluma stari ir cieši kopa, bet pie 250m - var paslidet garām
        spacing_factor = 1.0
        if self.sensor.spacing >= 200:
            spacing_factor = 0.85  # 15% iespeja palaist garam
        elif self.sensor.spacing >= 150:
            spacing_factor = 0.92  # 8% iespeja palaist garam
        elif self.sensor.spacing >= 100:
            spacing_factor = 0.97  # 3% iespeja palaist garam

        # Parbauda katru segmentu trajektorija pret katru sensoru
        for i in range(len(animal_path) - 1):
            p1 = animal_path[i]
            p2 = animal_path[i+1]
            t1 = times[i]
            t2 = times[i+1]

            for sensor in self.sensors:
                seg = sensor.get_segment()
                pt = intersection_point(p1, p2, seg[0], seg[1])
                if pt is not None:
                    # Likumainos posmos arejais sensors var nesasniegt vienmer (akla zona)
                    if self.road.is_curved and sensor.level == 'L1':
                        # 15% varbutiba, ka stars netrāpa
                        if np.random.random() < 0.15:
                            continue

                    # Sensoru attaluma faktors
                    if np.random.random() > spacing_factor:
                        continue

                    # Izmera filtrs (mazi dzivnieki var palaist garam)
                    if np.random.random() > size_detection_prob:
                        continue

                    # Sensora ticamiba (96-99% atkariga no laikapstakliem)
                    sensor_reliability = np.random.uniform(0.96, 0.99)
                    if np.random.random() > sensor_reliability:
                        continue

                    # Aprekina krustosanas laiku (linejara interpolacija)
                    seg_len = np.hypot(p2[0]-p1[0], p2[1]-p1[1])
                    cross_len = np.hypot(pt[0]-p1[0], pt[1]-p1[1])
                    if seg_len > 0:
                        t_cross = t1 + (cross_len / seg_len) * (t2 - t1)
                    else:
                        t_cross = t1
                    events.append({
                        'time': t_cross,
                        'sensor_id': sensor.id,
                        'side': sensor.side,
                        'level': sensor.level,
                        'x': pt[0],
                        'y': pt[1]
                    })

        # Pievieno apkartejas vides trokšni - 5-10% iespeja, ka kads sensors generee viltus signalu
        # (visla, putns, lapas)
        noise_prob = 0.08 if not self.road.is_curved else 0.12
        if np.random.random() < noise_prob and animal_path:
            # Generee viltus signalu nejaušā sensora
            random_sensor = random.choice(self.sensors)
            random_time = np.random.uniform(0, max(times))
            events.append({
                'time': random_time,
                'sensor_id': random_sensor.id,
                'side': random_sensor.side,
                'level': random_sensor.level,
                'x': (random_sensor.x_start + random_sensor.x_end) / 2,
                'y': random_sensor.y,
                'is_noise': True
            })

        events.sort(key=lambda e: e['time'])
        return events


# ============================================================================
# 4. BRIDINAJUMA LOGIKAS ALGORITMS

class WarningLogic:
    """Bridinajuma logikas algoritms (divu limenu apstiprinasanas)"""

    def __init__(self, time_window: float = 30.0, two_level: bool = True):
        self.time_window = time_window  # Sekundes
        self.two_level = two_level

    def process_events(self, events: List[dict]) -> Tuple[bool, Optional[float]]:
        """Apstrada sensoru notikumus un atgriez:
        - vai bridinajums tika aktivizets (True/False)
        - cikta tas tika aktivizets (laiks vai None)"""

        if not events:
            return False, None

        if not self.two_level:
            # Viena limena sistema: jebkurs sensora signals = bridinajums
            return True, events[0]['time']

        # Divu limenu sistema: gaida L1 -> L2 secibu vienas puses
        for i, e1 in enumerate(events):
            if e1['level'] != 'L1':
                continue
            # Mekle L2 notikumu tajā pasa puse, virs laika logs
            for e2 in events[i+1:]:
                if e2['time'] - e1['time'] > self.time_window:
                    break
                if e2['side'] == e1['side'] and e2['level'] == 'L2':
                    # Bridinajums aktivizets!
                    return True, e2['time']
        return False, None


# ============================================================================
# 5. DZIVNIEKU GENERATORS

def generate_animal_trajectory(road: RoadConfig, animal: AnimalConfig,
                                approach_road: bool = True,
                                forced_side: Optional[str] = None) -> Tuple[List, List, dict]:
    """Generē viena dzivnieka trajektoriju.

    approach_road: True = dzivnieks tuvojas celam, False = attalinas
    forced_side: 'left' / 'right' / None (nejaussa)

    Atgriez: (path_points, times, metadata)
    """
    # Izveles ce'la pusi
    side = forced_side if forced_side else random.choice(['left', 'right'])

    # Atrums no normalu sadalijuma diapazona centra
    speed_mean = (animal.speed_min + animal.speed_max) / 2
    speed_std = (animal.speed_max - animal.speed_min) / 4
    speed = np.clip(np.random.normal(speed_mean, speed_std),
                    animal.speed_min, animal.speed_max)

    # Sakuma X pozicija (jebkur uz cela posma)
    x_start = np.random.uniform(20, road.length - 20)

    # Y pozicija (atkariga no puses un virziena)
    y_far = 30.0  # Meza zona ir 30 m no celas centra
    if side == 'left':
        if approach_road:
            y_start = -y_far
            y_end = np.random.uniform(-2, 2)  # Kerme'na centrs uz brauktuves
        else:
            y_start = -8  # Sak no parmales
            y_end = -y_far  # Attalinas mezā
    else:  # right
        if approach_road:
            y_start = y_far
            y_end = np.random.uniform(-2, 2)
        else:
            y_start = 8
            y_end = y_far

    # Trajektorijas lenkis (perpendiculara +/- nobide)
    angle_offset = np.random.uniform(-45, 45)  # +/- 45 grader perpendiculari
    angle_rad = np.radians(angle_offset)

    # Beigu X pozicija (ar lenka nobidi)
    dy = y_end - y_start
    dx = dy * np.tan(angle_rad)
    x_end = x_start + dx

    # Aprekina trajektorijas garumu un laiku
    path_length = np.hypot(x_end - x_start, y_end - y_start)
    duration = path_length / speed

    # Generē trajektorijas punktus (parsim lieliem lekieniem)
    n_points = max(50, int(path_length))
    times = np.linspace(0, duration, n_points)
    xs = np.linspace(x_start, x_end, n_points)
    ys = np.linspace(y_start, y_end, n_points)

    # Pievieno mazu trokšni trajektorijai (dabiska kustiba)
    noise_x = np.random.normal(0, 0.3, n_points)
    noise_y = np.random.normal(0, 0.3, n_points)
    xs = xs + noise_x
    ys = ys + noise_y

    path = list(zip(xs.tolist(), ys.tolist()))

    metadata = {
        'animal_type': animal.name,
        'speed': speed,
        'side': side,
        'approach_road': approach_road,
        'angle_offset': angle_offset,
        'duration': duration,
        'body_size': animal.body_size,
        'reaches_road': approach_road and abs(y_end) < road.road_width / 2 + 1
    }

    return path, times.tolist(), metadata


# ============================================================================
# 6. SIMULACIJAS DZINEJS

@dataclass
class SimulationResult:
    """Vienas iteracijas rezultats"""
    detected: bool                  # Vai dzivnieks tika noteikts
    warning_activated: bool         # Vai bridinajums tika aktivizets
    warning_time: Optional[float]   # Laiks lidz bridinajumam
    correct_warning: bool           # Vai bridinajums bija pareizs
    false_alarm: bool               # Viltus trauksme
    missed_detection: bool          # Palaista detekcija
    animal_metadata: dict           # Dzivnieka info
    sufficient_braking: Optional[bool] = None  # Vai bremzesanas attalums pietiek


def run_single_simulation(road: RoadConfig, sensor_cfg: SensorConfig,
                          vehicle: VehicleConfig, animal_type: str,
                          two_level: bool = True,
                          approach_road: bool = True) -> SimulationResult:
    """Veic vienu simulacijas iteraciju"""

    animal = ANIMAL_TYPES[animal_type]
    sys = SensorSystem(road, sensor_cfg, two_level=two_level)
    logic = WarningLogic(time_window=30.0, two_level=two_level)

    # Generē dzivnieka trajektoriju
    path, times, meta = generate_animal_trajectory(road, animal, approach_road=approach_road)

    # Detektē sensoru notikumus
    events = sys.detect_crossing(path, animal.body_size, times)

    # Apstrada notikumus ar bridinajuma logiku
    warning_activated, warning_time = logic.process_events(events)

    detected = len(events) > 0

    # Klasifikacija (patiess/viltus pozitivs/negativs)
    reaches_road = meta['reaches_road']

    if warning_activated and reaches_road:
        correct_warning = True
        false_alarm = False
        missed_detection = False
    elif warning_activated and not reaches_road:
        correct_warning = False
        false_alarm = True
        missed_detection = False
    elif not warning_activated and reaches_road:
        correct_warning = False
        false_alarm = False
        missed_detection = True
    else:
        correct_warning = True  # Patiess negatīvais (nav apdrauduma, nav signala)
        false_alarm = False
        missed_detection = False

    # Bremzesanas attaluma novertejums
    sufficient_braking = None
    if warning_activated and reaches_road and warning_time is not None:
        # Reālistiska situācija: brīdī, kad LED gaismas iedegas, vaditajs var būt
        # dažādos attalumos no negadijuma vietas. Da'aja gadijumu vaditajs ir tuvu
        # un nepaspēs apturēt, daļā - tālu un paspēs.
        # Vienmerigs sadalijums no 30 līdz 200 metriem
        vehicle_distance_at_warning = np.random.uniform(30, 200)  # m

        # Vai stopping_distance ir mazaks par vaditaja attalumu lidz negadijuma vietai?
        sufficient_braking = vehicle.stopping_distance < vehicle_distance_at_warning

    return SimulationResult(
        detected=detected,
        warning_activated=warning_activated,
        warning_time=warning_time,
        correct_warning=correct_warning,
        false_alarm=false_alarm,
        missed_detection=missed_detection,
        animal_metadata=meta,
        sufficient_braking=sufficient_braking
    )


def run_scenario(scenario_name: str, n_iterations: int = 1000, **kwargs) -> pd.DataFrame:
    """Veic vienu scenariju ar n iteracijam"""
    results = []

    road = kwargs.get('road', RoadConfig())
    sensor_cfg = kwargs.get('sensor_cfg', SensorConfig())
    vehicle = kwargs.get('vehicle', VehicleConfig())
    animal_types = kwargs.get('animal_types', ['stirna'])
    two_level = kwargs.get('two_level', True)
    approach_ratio = kwargs.get('approach_ratio', 0.7)  # 70% tuvojas

    for i in range(n_iterations):
        animal_type = random.choice(animal_types)
        approach = random.random() < approach_ratio

        res = run_single_simulation(road, sensor_cfg, vehicle, animal_type,
                                     two_level=two_level, approach_road=approach)

        results.append({
            'scenario': scenario_name,
            'iteration': i,
            'animal_type': animal_type,
            'approach_road': approach,
            'detected': res.detected,
            'warning_activated': res.warning_activated,
            'warning_time': res.warning_time,
            'correct_warning': res.correct_warning,
            'false_alarm': res.false_alarm,
            'missed_detection': res.missed_detection,
            'sufficient_braking': res.sufficient_braking,
            'reaches_road': res.animal_metadata['reaches_road'],
            'speed': res.animal_metadata['speed'],
            'side': res.animal_metadata['side']
        })

    return pd.DataFrame(results)


# ============================================================================
# 7. VIZUALIZACIJAS FUNKCIJAS

def visualize_road_and_sensors(road: RoadConfig, sensor_cfg: SensorConfig,
                                 trajectories: List[Tuple[List, dict]] = None,
                                 save_path: str = None):
    """Vizualizē cela posmu, sensorus un dzivnieku trajektorijas"""
    fig, ax = plt.subplots(figsize=(14, 7))

    # Brauktuve
    road_y = road.road_width / 2
    ax.add_patch(patches.Rectangle((0, -road_y), road.length, road.road_width,
                                    facecolor='#444444', edgecolor='black'))

    # Brauktuves dalitajlinija (centrs)
    ax.plot([0, road.length], [0, 0], 'w--', linewidth=1, alpha=0.7)

    # Meza zona
    ax.add_patch(patches.Rectangle((0, road_y + 2), road.length, 25,
                                    facecolor='#2d5016', alpha=0.3))
    ax.add_patch(patches.Rectangle((0, -road_y - 27), road.length, 25,
                                    facecolor='#2d5016', alpha=0.3))

    # Sensoru sistema
    sys = SensorSystem(road, sensor_cfg, two_level=True)

    for s in sys.sensors:
        color = '#ff4444' if s.level == 'L1' else '#ff9944'
        ax.plot([s.x_start, s.x_end], [s.y, s.y], color=color,
                linewidth=2, alpha=0.8)
        # Stabini galapunktos
        ax.plot(s.x_start, s.y, 'ks', markersize=4)
        ax.plot(s.x_end, s.y, 'ks', markersize=4)

    # Dzivnieku trajektorijas
    if trajectories:
        for path, meta in trajectories:
            color = 'red' if meta.get('reaches_road') else 'orange'
            xs = [p[0] for p in path]
            ys = [p[1] for p in path]
            ax.plot(xs, ys, '-', color=color, linewidth=1.5, alpha=0.7)
            # Sakuma punkts
            ax.plot(xs[0], ys[0], 'o', color=color, markersize=8)

    # Apzimejumi
    ax.plot([], [], 'r-', linewidth=2, label='Areja barjera (L1)')
    ax.plot([], [], color='#ff9944', linewidth=2, label='Iekseja barjera (L2)')
    ax.plot([], [], 'r-', linewidth=1.5, label='Tuvojas celam', alpha=0.7)
    ax.plot([], [], color='orange', linewidth=1.5, label='Attalinas', alpha=0.7)

    ax.set_xlim(-10, road.length + 10)
    ax.set_ylim(-30, 30)
    ax.set_xlabel('X koordinate (m) - cela garums')
    ax.set_ylabel('Y koordinate (m) - skersvirziens')
    ax.set_title(f'Sensoru barjeru sistemas vizualizacija\n'
                 f'Cela posms: {road.length}m, sensoru attalums: {sensor_cfg.spacing}m')
    ax.legend(loc='upper right')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"  Saglabats: {save_path}")
    plt.close()


# ============================================================================
# 7a. STRESA TESTS - vairaki dzivnieki vienlaikus


def run_stress_test(road: RoadConfig, sensor_cfg: SensorConfig,
                    vehicle: VehicleConfig, n_animals_simultaneous: int,
                    n_runs: int = 200, two_level: bool = True) -> pd.DataFrame:
    """Stresa tests: simule N dzivnieku vienlaicigu tuvosanos celam.

    Galvenais izaicinajums: kad vairaki dzivnieki krusto sensorus paraleli,
    signali no dazadiem dzivniekiem var sajaukties, izraisot viltus
    trauksmes vai palaistas detekcijas.
    """
    results = []

    for run_idx in range(n_runs):
        sys = SensorSystem(road, sensor_cfg, two_level=two_level)
        logic = WarningLogic(time_window=30.0, two_level=two_level)

        all_events = []
        animal_metas = []

        for ai in range(n_animals_simultaneous):
            atype = random.choice(['stirna', 'meza_cuka', 'briedis'])
            animal = ANIMAL_TYPES[atype]
            approach = random.random() < 0.8

            path, times, meta = generate_animal_trajectory(road, animal,
                                                            approach_road=approach)

            # Laika nobide - dzivnieki paradās dazados laikos 0-10 sek
            time_offset = random.uniform(0, 10)
            shifted_times = [t + time_offset for t in times]

            events = sys.detect_crossing(path, animal.body_size, shifted_times)
            for e in events:
                e['animal_id'] = ai
            all_events.extend(events)
            animal_metas.append({
                'animal_id': ai,
                'reaches_road': meta['reaches_road'],
                'approach': approach
            })

        # Sortē notikumus pec laika (ka tas notiktu realā sistemā)
        all_events.sort(key=lambda e: e['time'])

        # Apstradā visus notikumus k vienu plūsmu
        warning_activations = process_multi_animal_events(all_events, logic)

        # Aprekina rezultatus
        animals_reaching_road = sum(1 for m in animal_metas if m['reaches_road'])
        total_warnings = len(warning_activations)

        correct_detections = min(total_warnings, animals_reaching_road)
        false_alarms = max(0, total_warnings - animals_reaching_road)
        missed = max(0, animals_reaching_road - total_warnings)

        detection_rate = correct_detections / max(1, animals_reaching_road)
        false_alarm_rate = false_alarms / max(1, n_animals_simultaneous)
        miss_rate = missed / max(1, animals_reaching_road)

        results.append({
            'run': run_idx,
            'n_animals': n_animals_simultaneous,
            'animals_reaching_road': animals_reaching_road,
            'total_warnings': total_warnings,
            'correct_detections': correct_detections,
            'false_alarms': false_alarms,
            'missed': missed,
            'detection_rate': detection_rate,
            'false_alarm_rate': false_alarm_rate,
            'miss_rate': miss_rate
        })

    return pd.DataFrame(results)


def process_multi_animal_events(all_events, logic: WarningLogic) -> List[dict]:
    """Apstrada visu dzivnieku sensoru notikumus kopā.
    Sistema NEZINA, kurš dzivnieks atstaja kuru signalu - ta mekle
    JEBKURU L2 signalu pec L1 signala uz tās pas puses noteikta laika logā.
    """
    if not all_events:
        return []

    if not logic.two_level:
        return [{'time': all_events[0]['time']}]

    warnings = []
    used_events = set()

    for i, e1 in enumerate(all_events):
        if i in used_events:
            continue
        if e1['level'] != 'L1':
            continue

        # Mekle L2 noteikta laika logā uz tās pas puses
        for j in range(i+1, len(all_events)):
            if j in used_events:
                continue
            e2 = all_events[j]
            if e2['time'] - e1['time'] > logic.time_window:
                break
            if e2['side'] == e1['side'] and e2['level'] == 'L2':
                warnings.append({
                    'time': e2['time'],
                    'matched_l1': i,
                    'matched_l2': j
                })
                used_events.add(i)
                used_events.add(j)
                break

    return warnings


# ============================================================================
# 8. SCENARIJU DEFINICIJA UN PALAISANA

def run_all_scenarios(n_iter: int = 1000, output_dir: str = './output'):
    """Palaiž visus 7 scenarijus"""
    os.makedirs(output_dir, exist_ok=True)
    all_results = {}

    print("=" * 70)
    print("SENSORU BARJERU SISTEMAS SIMULACIJA - VISI SCENARIJI")
    print("=" * 70)

    # ----- S1: Bazes scenarijs -----
    print(f"\n[S1] Bazes scenarijs (taisns posms, ABE-100, stirna, 90 km/h)...")
    df = run_scenario('S1_baze', n_iterations=n_iter,
                       road=RoadConfig(length=400), sensor_cfg=SensorConfig(spacing=100),
                       vehicle=VehicleConfig(speed_kmh=90),
                       animal_types=['stirna'], two_level=True)
    all_results['S1'] = df
    print(f"  Detekcijas precizitate: {df['warning_activated'][df['reaches_road']].mean()*100:.1f}%")
    print(f"  Viltus trauksmes biezums: {df['false_alarm'].mean()*100:.1f}%")

    # ----- S2: Sensoru attaluma ietekme -----
    print(f"\n[S2] Sensoru attaluma ietekme...")
    s2_results = []
    for spacing in [50, 100, 150, 200, 250]:
        df = run_scenario(f'S2_d{spacing}', n_iterations=n_iter,
                          road=RoadConfig(length=400),
                          sensor_cfg=SensorConfig(spacing=spacing),
                          animal_types=['stirna'], two_level=True)
        df['spacing'] = spacing
        s2_results.append(df)
        det_rate = df['warning_activated'][df['reaches_road']].mean()*100
        print(f"  Attalums {spacing}m: detekcija {det_rate:.1f}%, "
              f"viltus trauksme {df['false_alarm'].mean()*100:.1f}%")
    all_results['S2'] = pd.concat(s2_results, ignore_index=True)

    # ----- S3: Cela geometrijas ietekme (taisns vs likumains) -----
    print(f"\n[S3] Cela geometrijas ietekme...")
    s3_results = []
    # Taisns
    df_straight = run_scenario('S3_straight', n_iterations=n_iter,
                                road=RoadConfig(length=400, is_curved=False),
                                sensor_cfg=SensorConfig(spacing=100),
                                animal_types=['stirna'], two_level=True)
    df_straight['geometry'] = 'taisns'
    s3_results.append(df_straight)
    # Likumains (samazinats sensoru attalums + samazinats darbibas radius)
    df_curved = run_scenario('S3_curved', n_iterations=n_iter,
                              road=RoadConfig(length=400, is_curved=True),
                              sensor_cfg=SensorConfig(spacing=50, detection_range=50),
                              animal_types=['stirna'], two_level=True)
    df_curved['geometry'] = 'likumains'
    s3_results.append(df_curved)
    all_results['S3'] = pd.concat(s3_results, ignore_index=True)

    for geom, df in [('taisns', df_straight), ('likumains', df_curved)]:
        det_rate = df['warning_activated'][df['reaches_road']].mean()*100
        print(f"  {geom}: detekcija {det_rate:.1f}%, "
              f"viltus trauksme {df['false_alarm'].mean()*100:.1f}%")

    # ----- S4: Dzivnieka tipa ietekme -----
    print(f"\n[S4] Dzivnieka tipa ietekme...")
    s4_results = []
    for atype in ['stirna', 'meza_cuka', 'briedis', 'lapsa']:
        df = run_scenario(f'S4_{atype}', n_iterations=n_iter,
                          animal_types=[atype], two_level=True)
        df['animal_focus'] = atype
        s4_results.append(df)
        det_rate = df['warning_activated'][df['reaches_road']].mean()*100
        print(f"  {ANIMAL_TYPES[atype].name}: detekcija {det_rate:.1f}%")
    all_results['S4'] = pd.concat(s4_results, ignore_index=True)

    # ----- S5: Transporta atruma ietekme -----
    print(f"\n[S5] Transporta atruma ietekme (bremzesanas pietiekamība)...")
    s5_results = []
    for speed in [50, 70, 90]:
        df = run_scenario(f'S5_v{speed}', n_iterations=n_iter,
                          vehicle=VehicleConfig(speed_kmh=speed),
                          animal_types=['stirna'], two_level=True)
        df['vehicle_speed'] = speed
        s5_results.append(df)
        # Pietiekamas bremzesanas procents (no aktivizetajiem bridinajumiem)
        warned = df[df['warning_activated'] & df['reaches_road']]
        if len(warned) > 0:
            suff = warned['sufficient_braking'].mean() * 100
            print(f"  Atrums {speed} km/h: pietiekama bremzesana {suff:.1f}%")
    all_results['S5'] = pd.concat(s5_results, ignore_index=True)

    # ----- S6: Viena vs divu limenu sistema -----
    print(f"\n[S6] Viena vs divu limenu sistemas salidzinajums...")
    s6_results = []
    df_one = run_scenario('S6_one_level', n_iterations=n_iter,
                          animal_types=['stirna'], two_level=False)
    df_one['system'] = 'viens_limens'
    s6_results.append(df_one)
    df_two = run_scenario('S6_two_level', n_iterations=n_iter,
                          animal_types=['stirna'], two_level=True)
    df_two['system'] = 'divi_limeni'
    s6_results.append(df_two)
    all_results['S6'] = pd.concat(s6_results, ignore_index=True)

    for sys_type, df in [('viens limens', df_one), ('divi limeni', df_two)]:
        det = df['warning_activated'][df['reaches_road']].mean()*100
        fa = df['false_alarm'].mean()*100
        print(f"  {sys_type}: detekcija {det:.1f}%, viltus trauksme {fa:.1f}%")

    # ----- S7: STRESA TESTS - Vairaki dzivnieki vienlaikus -----
    print(f"\n[S7] STRESA TESTS - vairaki dzivnieki vienlaikus...")
    print(f"  (modele situaciju, kad N dzivnieki tuvojas celam vienlaicigi)")
    s7_results = []
    for n_animals in [1, 2, 5, 10, 20, 50]:
        n_runs = max(100, n_iter // n_animals)  # mazak iteraciju lielakam N
        df = run_stress_test(road=RoadConfig(length=400),
                              sensor_cfg=SensorConfig(spacing=100),
                              vehicle=VehicleConfig(speed_kmh=90),
                              n_animals_simultaneous=n_animals,
                              n_runs=n_runs)
        df['n_animals'] = n_animals
        s7_results.append(df)
        det_rate = df['detection_rate'].mean() * 100
        fa_rate = df['false_alarm_rate'].mean() * 100
        miss_rate = df['miss_rate'].mean() * 100
        print(f"  {n_animals:2d} dzivnieki: detekcija {det_rate:.1f}%, "
              f"viltus trauksme {fa_rate:.1f}%, palaisti {miss_rate:.1f}%")
    all_results['S7'] = pd.concat(s7_results, ignore_index=True)

    # Saglabā visus rezultatus
    for key, df in all_results.items():
        df.to_csv(f'{output_dir}/results_{key}.csv', index=False)
    print(f"\n✓ Visi CSV faili saglabati maple: {output_dir}")

    return all_results


# ============================================================================
# 9. GRAFIKU GENERESANA

def generate_all_charts(results: dict, output_dir: str = './output'):
    """Generē visus grafikus tresajai nodalai"""
    os.makedirs(output_dir, exist_ok=True)

    plt.rcParams.update({'font.size': 11, 'font.family': 'sans-serif'})

    # SLIEKSNIS: sistema uzskatama par efektivu, ja detekcija >= 85%
    THRESHOLD = 85.0

    # ===== Grafiks 1: S2 - Sensoru attaluma ietekme =====
    df = results['S2']
    spacings = sorted(df['spacing'].unique())
    det_rates = []
    fa_rates = []
    for s in spacings:
        sub = df[df['spacing'] == s]
        det_rates.append(sub['warning_activated'][sub['reaches_road']].mean()*100)
        fa_rates.append(sub['false_alarm'].mean()*100)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(spacings, det_rates, 'o-', color='#2E7D32', linewidth=2, markersize=10, label='Detekcijas precizitate')
    ax1.axhline(y=THRESHOLD, color='#FF6F00', linestyle='--', linewidth=2,
                 alpha=0.8, label=f'Pieņemamais slieksnis ({THRESHOLD:.0f}%)')
    ax1.set_xlabel('Attalums starp sensoriem (m)', fontsize=12)
    ax1.set_ylabel('Detekcijas precizitate (%)', color='#2E7D32', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='#2E7D32')
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=10)

    # Anotē, kuri attalumi izturi sliekni
    for sp, dr in zip(spacings, det_rates):
        marker = '✓' if dr >= THRESHOLD else '✗'
        color = '#2E7D32' if dr >= THRESHOLD else '#C62828'
        ax1.annotate(f'{marker} {dr:.0f}%', xy=(sp, dr),
                      xytext=(0, 12), textcoords='offset points',
                      ha='center', fontsize=9, color=color, fontweight='bold')

    ax2 = ax1.twinx()
    ax2.plot(spacings, fa_rates, 's--', color='#C62828', linewidth=2, markersize=10, label='Viltus trauksme')
    ax2.set_ylabel('Viltus trauksmes biezums (%)', color='#C62828', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='#C62828')
    ax2.set_ylim(0, max(fa_rates)*1.5 + 5)

    plt.title('S2: Sensoru attaluma ietekme uz sistemas efektivitati', fontsize=13)
    fig.tight_layout()
    plt.savefig(f'{output_dir}/grafiks_S2_sensoru_attalums.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saglabats: grafiks_S2_sensoru_attalums.png")

    # ===== Grafiks 2: S3 - Geometrijas ietekme =====
    df = results['S3']
    fig, ax = plt.subplots(figsize=(8, 6))
    geom_data = []
    for geom in ['taisns', 'likumains']:
        sub = df[df['geometry'] == geom]
        det = sub['warning_activated'][sub['reaches_road']].mean()*100
        fa = sub['false_alarm'].mean()*100
        geom_data.append((geom, det, fa))

    geoms = [g[0] for g in geom_data]
    dets = [g[1] for g in geom_data]
    fas = [g[2] for g in geom_data]

    x = np.arange(len(geoms))
    width = 0.35
    ax.bar(x - width/2, dets, width, label='Detekcijas precizitate', color='#2E7D32')
    ax.bar(x + width/2, fas, width, label='Viltus trauksme', color='#C62828')
    ax.axhline(y=THRESHOLD, color='#FF6F00', linestyle='--', linewidth=2,
                alpha=0.8, label=f'Slieksnis ({THRESHOLD:.0f}%)')
    ax.set_xticks(x)
    ax.set_xticklabels([g.capitalize() for g in geoms])
    ax.set_ylabel('Procenti (%)')
    ax.set_title('S3: Cela geometrijas ietekme uz sistemas darbibu')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, v in enumerate(dets):
        marker = '✓' if v >= THRESHOLD else '✗'
        ax.text(i - width/2, v + 2, f'{marker} {v:.1f}%', ha='center', fontweight='bold')
    for i, v in enumerate(fas):
        ax.text(i + width/2, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/grafiks_S3_geometrija.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saglabats: grafiks_S3_geometrija.png")

    # ===== Grafiks 3: S4 - Dzivnieka tipa ietekme =====
    df = results['S4']
    fig, ax = plt.subplots(figsize=(10, 6))
    animal_data = []
    for atype in ['stirna', 'meza_cuka', 'briedis', 'lapsa']:
        sub = df[df['animal_focus'] == atype]
        det = sub['warning_activated'][sub['reaches_road']].mean()*100
        animal_data.append((ANIMAL_TYPES[atype].name, det))

    names = [a[0] for a in animal_data]
    dets = [a[1] for a in animal_data]
    colors = ['#1976D2', '#7B1FA2', '#F57C00', '#388E3C']

    bars = ax.bar(names, dets, color=colors)
    ax.axhline(y=THRESHOLD, color='#FF6F00', linestyle='--', linewidth=2,
                alpha=0.8, label=f'Slieksnis ({THRESHOLD:.0f}%)')
    ax.set_ylabel('Detekcijas precizitate (%)')
    ax.set_title('S4: Detekcijas precizitate atkariga no dzivnieka tipa')
    ax.set_ylim(0, 105)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')

    for bar, v in zip(bars, dets):
        marker = '✓' if v >= THRESHOLD else '✗'
        ax.text(bar.get_x() + bar.get_width()/2, v + 2, f'{marker} {v:.1f}%',
                ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/grafiks_S4_dzivnieki.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saglabats: grafiks_S4_dzivnieki.png")

    # ===== Grafiks 4: S5 - Bremzesanas pietiekamība =====
    df = results['S5']
    fig, ax = plt.subplots(figsize=(10, 6))
    speeds = [50, 70, 90]
    suff_rates = []
    for speed in speeds:
        sub = df[df['vehicle_speed'] == speed]
        warned = sub[sub['warning_activated'] & sub['reaches_road']]
        if len(warned) > 0:
            suff_rates.append(warned['sufficient_braking'].mean()*100)
        else:
            suff_rates.append(0)

    # Bremzesanas attalums katram atrumam
    stop_dists = [VehicleConfig(speed_kmh=s).stopping_distance for s in speeds]

    ax.bar([f'{s} km/h' for s in speeds], suff_rates, color=['#43A047', '#FB8C00', '#E53935'])
    ax.axhline(y=THRESHOLD, color='#1976D2', linestyle='--', linewidth=2,
                alpha=0.8, label=f'Mērķis ({THRESHOLD:.0f}%)')
    ax.set_ylabel('Pietiekama bremzesanas attaluma proporcija (%)')
    ax.set_title('S5: Vai bridinajuma laiks ir pietiekams transportlidzekla apturēsanai')
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for i, (v, sd) in enumerate(zip(suff_rates, stop_dists)):
        marker = '✓' if v >= THRESHOLD else '✗'
        ax.text(i, v + 2, f'{marker} {v:.1f}%', ha='center', fontweight='bold')
        ax.text(i, v - 5, f'(D={sd:.1f}m)', ha='center', fontsize=9, color='white')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/grafiks_S5_bremzesana.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saglabats: grafiks_S5_bremzesana.png")

    # ===== Grafiks 5: S6 - 1 vs 2 limeni =====
    df = results['S6']
    fig, ax = plt.subplots(figsize=(9, 6))

    sys_data = []
    for sys_type in ['viens_limens', 'divi_limeni']:
        sub = df[df['system'] == sys_type]
        det = sub['warning_activated'][sub['reaches_road']].mean()*100
        fa = sub['false_alarm'].mean()*100
        sys_data.append((sys_type, det, fa))

    labels = ['Viens limenis', 'Divi limeni']
    dets = [s[1] for s in sys_data]
    fas = [s[2] for s in sys_data]

    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width/2, dets, width, label='Detekcijas precizitate', color='#2E7D32')
    ax.bar(x + width/2, fas, width, label='Viltus trauksme', color='#C62828')
    ax.axhline(y=THRESHOLD, color='#FF6F00', linestyle='--', linewidth=2,
                alpha=0.8, label=f'Slieksnis ({THRESHOLD:.0f}%)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Procenti (%)')
    ax.set_title('S6: Viena vs divu limenu sensoru sistemas salidzinajums')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)

    for i, v in enumerate(dets):
        marker = '✓' if v >= THRESHOLD else '✗'
        ax.text(i - width/2, v + 2, f'{marker} {v:.1f}%', ha='center', fontweight='bold')
    for i, v in enumerate(fas):
        ax.text(i + width/2, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/grafiks_S6_limeni.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saglabats: grafiks_S6_limeni.png")

    # ===== Grafiks 7: S7 - STRESA TESTS =====
    df = results['S7']
    n_anims = sorted(df['n_animals'].unique())
    det_rates_s7 = []
    fa_rates_s7 = []
    miss_rates_s7 = []
    for n in n_anims:
        sub = df[df['n_animals'] == n]
        det_rates_s7.append(sub['detection_rate'].mean()*100)
        fa_rates_s7.append(sub['false_alarm_rate'].mean()*100)
        miss_rates_s7.append(sub['miss_rate'].mean()*100)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(n_anims, det_rates_s7, 'o-', color='#2E7D32', linewidth=2.5,
            markersize=12, label='Detekcijas precizitate')
    ax.plot(n_anims, fa_rates_s7, 's--', color='#C62828', linewidth=2,
            markersize=10, label='Viltus trauksme')
    ax.plot(n_anims, miss_rates_s7, '^:', color='#7B1FA2', linewidth=2,
            markersize=10, label='Palaisti garām')
    ax.axhline(y=THRESHOLD, color='#FF6F00', linestyle='--', linewidth=2,
                alpha=0.8, label=f'Pieņemamais slieksnis ({THRESHOLD:.0f}%)')

    ax.set_xlabel('Vienlaicigi dzivnieku skaits', fontsize=12)
    ax.set_ylabel('Procenti (%)', fontsize=12)
    ax.set_title('S7: STRESA TESTS - Sistemas darbiba pie palielinata dzivnieku skaita',
                  fontsize=13)
    ax.set_xticks(n_anims)
    ax.set_ylim(0, 105)
    ax.legend(loc='center right', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Atrod, kur sistēma "lūzt"
    for i, (n, dr) in enumerate(zip(n_anims, det_rates_s7)):
        marker = '✓' if dr >= THRESHOLD else '✗'
        color = '#2E7D32' if dr >= THRESHOLD else '#C62828'
        ax.annotate(f'{marker} {dr:.0f}%', xy=(n, dr),
                     xytext=(0, 15), textcoords='offset points',
                     ha='center', fontsize=10, color=color, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/grafiks_S7_stresa_tests.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saglabats: grafiks_S7_stresa_tests.png")

    # ===== Grafiks 6: Vizualizacija =====
    print("  Generē sistemas vizualizaciju...")
    road = RoadConfig(length=400)
    sensor_cfg = SensorConfig(spacing=100)

    # Generē 5 dzivnieku trajektorijas vizualizacijai
    trajectories = []
    for _ in range(5):
        animal = ANIMAL_TYPES[random.choice(['stirna', 'briedis', 'meza_cuka'])]
        path, times, meta = generate_animal_trajectory(road, animal, approach_road=True)
        trajectories.append((path, meta))
    for _ in range(2):
        animal = ANIMAL_TYPES['lapsa']
        path, times, meta = generate_animal_trajectory(road, animal, approach_road=False)
        trajectories.append((path, meta))

    visualize_road_and_sensors(road, sensor_cfg, trajectories,
                                save_path=f'{output_dir}/vizualizacija_sistema.png')


# ============================================================================
# 10. KOPSAVILKUMA TABULAS
# ============================================================================

def generate_summary_tables(results: dict, output_dir: str = './output'):
    """Generē kopsavilkuma tabulas treаja nodalai - ar pass/fail analizi"""

    THRESHOLD = 85.0  # Detekcijas slieksnis (%)
    MAX_FALSE_ALARM = 5.0  # Max pielaujamais viltus trauksmes biezums (%)

    summary_rows = []

    def add_row(name, det, fa, n_iter, detail=""):
        passed = det >= THRESHOLD and fa <= MAX_FALSE_ALARM
        summary_rows.append({
            'Scenarijs': name,
            'Detalas': detail,
            'Iteracijas': n_iter,
            'Detekcija (%)': f"{det:.1f}",
            'Viltus trauksme (%)': f"{fa:.1f}",
            'Vertejums': '✓ IZTUR' if passed else '✗ NEIZTUR',
            'pass': passed
        })

    # S1 - Bazes
    df = results['S1']
    det = df['warning_activated'][df['reaches_road']].mean()*100
    fa = df['false_alarm'].mean()*100
    add_row('S1 - Bazes scenarijs', det, fa, len(df), 'Taisns posms, 100m, stirna, 90 km/h')

    # S2 - Sensoru attalums
    df = results['S2']
    for spacing in sorted(df['spacing'].unique()):
        sub = df[df['spacing'] == spacing]
        det = sub['warning_activated'][sub['reaches_road']].mean()*100
        fa = sub['false_alarm'].mean()*100
        add_row(f'S2 - att. {spacing}m', det, fa, len(sub), f'Sensoru attalums {spacing}m')

    # S3 - Geometrija
    df = results['S3']
    for geom in ['taisns', 'likumains']:
        sub = df[df['geometry'] == geom]
        det = sub['warning_activated'][sub['reaches_road']].mean()*100
        fa = sub['false_alarm'].mean()*100
        add_row(f'S3 - {geom}', det, fa, len(sub), f'Cela tips: {geom}')

    # S4 - Dzivnieku tipi
    df = results['S4']
    for atype in ['stirna', 'meza_cuka', 'briedis', 'lapsa']:
        sub = df[df['animal_focus'] == atype]
        det = sub['warning_activated'][sub['reaches_road']].mean()*100
        fa = sub['false_alarm'].mean()*100
        add_row(f'S4 - {atype}', det, fa, len(sub),
                f'Tikai {ANIMAL_TYPES[atype].name} ({ANIMAL_TYPES[atype].body_size}m)')

    # S5 - Atrums (te svarīgs ir 'sufficient_braking')
    df = results['S5']
    for speed in [50, 70, 90]:
        sub = df[df['vehicle_speed'] == speed]
        det = sub['warning_activated'][sub['reaches_road']].mean()*100
        fa = sub['false_alarm'].mean()*100
        warned = sub[sub['warning_activated'] & sub['reaches_road']]
        braking = warned['sufficient_braking'].mean()*100 if len(warned) > 0 else 0
        add_row(f'S5 - {speed} km/h', det, fa, len(sub),
                f'Vaditaja paspēj apstaties: {braking:.1f}%')

    # S6 - Limeni
    df = results['S6']
    for sys_type, label in [('viens_limens', '1 limenis'), ('divi_limeni', '2 limeni')]:
        sub = df[df['system'] == sys_type]
        det = sub['warning_activated'][sub['reaches_road']].mean()*100
        fa = sub['false_alarm'].mean()*100
        add_row(f'S6 - {label}', det, fa, len(sub),
                f'Sensoru sistema: {label}')

    # S7 - Stresa tests
    df = results['S7']
    for n in sorted(df['n_animals'].unique()):
        sub = df[df['n_animals'] == n]
        det = sub['detection_rate'].mean()*100
        fa = sub['false_alarm_rate'].mean()*100
        add_row(f'S7 - {n} dzivnieki', det, fa, len(sub),
                f'{n} dzivnieki vienlaikus')

    summary_df = pd.DataFrame(summary_rows)

    # Saglabā galveno tabulu
    summary_df_export = summary_df.drop(columns=['pass'])
    summary_df_export.to_csv(f'{output_dir}/kopsavilkums.csv', index=False)

    # Pass/Fail kopsavilkums
    print("\n" + "=" * 90)
    print("PASS/FAIL KOPSAVILKUMS - Sistemas darbiba dazadu parametru gadijumos")
    print(f"Krteriji: Detekcija >= {THRESHOLD}%  UN  Viltus trauksme <= {MAX_FALSE_ALARM}%")
    print("=" * 90)
    print(summary_df_export.to_string(index=False))

    # Sistemas robezas
    print("\n" + "=" * 90)
    print("SISTEMAS ROBEZAS (pie kadiem parametriem sistema sak neiztur)")
    print("=" * 90)

    failed = summary_df[~summary_df['pass']]
    if len(failed) > 0:
        print("\nSistema NEIZTURI sekojos scenarijos:")
        for _, row in failed.iterrows():
            print(f"  ✗ {row['Scenarijs']:30s} - "
                  f"Det={row['Detekcija (%)']}%, FA={row['Viltus trauksme (%)']}%")
    else:
        print("\nSistema izturi visus testus.")

    # Saglabā robezu analizi atseviska fail
    boundary_rows = []
    boundary_rows.append({'Test': 'Sistemas robezu analize', 'Vērtība': ''})
    boundary_rows.append({'Test': 'Pielaujamais slieksnis (detekcija)', 'Vērtība': f'{THRESHOLD}%'})
    boundary_rows.append({'Test': 'Pielaujamais slieksnis (viltus trauksme)', 'Vērtība': f'{MAX_FALSE_ALARM}%'})
    boundary_rows.append({'Test': '', 'Vērtība': ''})
    boundary_rows.append({'Test': f'Kopejais scenariju skaits', 'Vērtība': str(len(summary_df))})
    boundary_rows.append({'Test': f'Izturetie scenariji', 'Vērtība': str((~summary_df['pass'].isin([False])).sum())})
    boundary_rows.append({'Test': f'Neizturetie scenariji', 'Vērtība': str((~summary_df['pass']).sum())})

    pd.DataFrame(boundary_rows).to_csv(f'{output_dir}/sistemas_robezas.csv', index=False)

    return summary_df


# ============================================================================
# 11. GALVENA FUNKCIJA
# ============================================================================

def main():
    output_dir = './output'
    n_iterations = 1000

    print("\n" + "=" * 70)
    print("BAKALAURA DARBA SIMULACIJA")
    print("Sensoru barjeru sistemas efektivitates analize")
    print("=" * 70)

    # Palaiž visus scenarijus
    results = run_all_scenarios(n_iter=n_iterations, output_dir=output_dir)

    # Generē grafikus
    print("\n" + "=" * 70)
    print("GRAFIKU GENERESANA")
    print("=" * 70)
    generate_all_charts(results, output_dir=output_dir)

    # Generē kopsavilkumu
    print("\n" + "=" * 70)
    print("KOPSAVILKUMS")
    print("=" * 70)
    generate_summary_tables(results, output_dir=output_dir)

    print("\n" + "=" * 70)
    print(f"✓ SIMULACIJA PABEIGTA. Visi rezultati saglabati: {output_dir}/")
    print("=" * 70)


if __name__ == '__main__':
    main()
