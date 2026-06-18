import cv2
import time
import logging
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
from ultralytics import YOLO

try:
    import winsound
    SOUND_AVAILABLE = True
except ImportError:
    SOUND_AVAILABLE = False

logging.basicConfig(
    filename="security_logs.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("VisionGuard")

YOLO_CLASSES_OF_INTEREST = {
    0:  "person",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    41: "cup",
    47: "apple",
    67: "cell phone",
    73: "book",
    76: "scissors",
    79: "toothbrush",
}

CONTAINER_CLASSES = {24, 26, 28}
ITEM_CLASSES = {39, 41, 47, 67, 73, 76, 79}
PERSON_CLASS = 0

BODY_ZONES = {
    "left_pocket":   (0.00, 0.60, 0.35, 0.90),
    "right_pocket":  (0.65, 0.60, 1.00, 0.90),
    "torso_jacket":  (0.10, 0.25, 0.90, 0.65),
    "waistband":     (0.15, 0.55, 0.85, 0.70),
    "backpack_est":  (0.05, 0.20, 0.95, 0.80),
}

HAND_ITEM_OVERLAP_THRESH = 0.15
OCCLUSION_DROP_THRESHOLD  = 0.35
OCCLUSION_WINDOW          = 8
MIN_CONCEALMENT_SECS      = 1.2
CONCEALMENT_CONFIRM_SECS  = 2.0
TRAJECTORY_HISTORY        = 15
HIGH_THEFT_ZONE           = [10, 80, 300, 460]
CHECKOUT_ZONE             = [330, 80, 630, 460]


class ConcealmentState(Enum):
    VISIBLE          = auto()
    IN_HAND          = auto()
    BEING_CONCEALED  = auto()
    CONCEALED        = auto()
    THEFT_SUSPECTED  = auto()
    CLEARED          = auto()


@dataclass
class ItemTrack:
    item_id:       int
    item_class:    int
    person_id:     Optional[int]              = None
    state:         ConcealmentState           = ConcealmentState.VISIBLE
    state_entered: float                      = field(default_factory=time.time)
    conf_history:  deque = field(default_factory=lambda: deque(maxlen=OCCLUSION_WINDOW))
    trajectory:    deque = field(default_factory=lambda: deque(maxlen=TRAJECTORY_HISTORY))
    alert_time:    Optional[float]   = None
    confidence_score: float          = 0.0
    last_seen:     float             = field(default_factory=time.time)
    concealment_zone: Optional[str]  = None

    def time_in_state(self) -> float:
        return time.time() - self.state_entered

    def transition(self, new_state: ConcealmentState):
        if new_state != self.state:
            logger.info(
                f"Item {self.item_id} (person {self.person_id}): "
                f"{self.state.name} → {new_state.name}"
            )
            self.state = new_state
            self.state_entered = time.time()


def person_zone_rects(person_box) -> dict[str, tuple]:
    x1, y1, x2, y2 = person_box
    w, h = x2 - x1, y2 - y1
    zones = {}
    for name, (fx1, fy1, fx2, fy2) in BODY_ZONES.items():
        zones[name] = (
            int(x1 + fx1 * w), int(y1 + fy1 * h),
            int(x1 + fx2 * w), int(y1 + fy2 * h),
        )
    return zones


def point_in_rect(cx: float, cy: float, rect: tuple) -> bool:
    rx1, ry1, rx2, ry2 = rect
    return rx1 <= cx <= rx2 and ry1 <= cy <= ry2


def iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    if ix2 < ix1 or iy2 < iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / union if union > 0 else 0.0


def trajectory_direction(traj: deque) -> Optional[np.ndarray]:
    if len(traj) < 4:
        return None
    recent = list(traj)[-4:]
    dx = recent[-1][0] - recent[0][0]
    dy = recent[-1][1] - recent[0][1]
    return np.array([dx, dy], dtype=float)


def confidence_trend(conf_hist: deque) -> float:
    if len(conf_hist) < 3:
        return 0.0
    arr = np.array(conf_hist)
    peak = arr.max()
    recent_mean = arr[-3:].mean()
    if peak == 0:
        return 0.0
    return (peak - recent_mean) / peak


class ConceaImentStateMachine:
    def __init__(self):
        self.tracks: dict[int, ItemTrack] = {}
        self.alert_log: list[dict] = []

    def get_or_create(self, item_id: int, item_class: int) -> ItemTrack:
        if item_id not in self.tracks:
            self.tracks[item_id] = ItemTrack(item_id=item_id, item_class=item_class)
        return self.tracks[item_id]

    def update(
        self,
        item_id:     int,
        item_class:  int,
        item_box:    tuple,
        item_conf:   float,
        person_id:   Optional[int],
        person_box:  Optional[tuple],
        hand_boxes:  list,
        current_time: float,
    ) -> ConcealmentState:

        track = self.get_or_create(item_id, item_class)
        track.person_id = person_id
        track.last_seen = current_time
        track.conf_history.append(item_conf)

        cx = (item_box[0] + item_box[2]) / 2
        cy = (item_box[1] + item_box[3]) / 2
        track.trajectory.append((cx, cy, current_time))

        if track.state == ConcealmentState.THEFT_SUSPECTED:
            return track.state

        hand_overlap = any(iou(item_box, h) >= HAND_ITEM_OVERLAP_THRESH for h in hand_boxes)
        motion_vec = trajectory_direction(track.trajectory)

        entering_zone = None
        if person_box is not None and motion_vec is not None:
            zones = person_zone_rects(person_box)
            projected_x = cx + motion_vec[0] * 3
            projected_y = cy + motion_vec[1] * 3
            for zone_name, zone_rect in zones.items():
                if point_in_rect(projected_x, projected_y, zone_rect):
                    entering_zone = zone_name
                    break

        conf_drop = confidence_trend(track.conf_history)
        significant_occlusion = conf_drop >= OCCLUSION_DROP_THRESHOLD

        if track.state == ConcealmentState.VISIBLE:
            if hand_overlap:
                track.transition(ConcealmentState.IN_HAND)

        elif track.state == ConcealmentState.IN_HAND:
            if not hand_overlap and entering_zone is None:
                track.transition(ConcealmentState.VISIBLE)
            elif (entering_zone is not None) or significant_occlusion:
                track.concealment_zone = entering_zone
                track.transition(ConcealmentState.BEING_CONCEALED)

        elif track.state == ConcealmentState.BEING_CONCEALED:
            if track.time_in_state() >= MIN_CONCEALMENT_SECS:
                if significant_occlusion or item_conf < 0.25:
                    track.transition(ConcealmentState.CONCEALED)
                elif not entering_zone and item_conf > 0.5:
                    track.transition(ConcealmentState.VISIBLE)

        elif track.state == ConcealmentState.CONCEALED:
            if track.time_in_state() >= CONCEALMENT_CONFIRM_SECS:
                track.confidence_score = min(
                    0.95, 0.60 + conf_drop * 0.5 + (0.20 if entering_zone else 0)
                )
                track.alert_time = current_time
                track.transition(ConcealmentState.THEFT_SUSPECTED)
                self._fire_alert(track)
            elif item_conf > 0.55:
                track.transition(ConcealmentState.VISIBLE)

        return track.state

    def mark_item_missing(self, item_id: int, current_time: float):
        if item_id not in self.tracks:
            return
        track = self.tracks[item_id]
        if track.state in (ConcealmentState.BEING_CONCEALED, ConcealmentState.IN_HAND):
            track.conf_history.append(0.0)
        if track.state == ConcealmentState.THEFT_SUSPECTED:
            return

    def _fire_alert(self, track: ItemTrack):
        record = {
            "item_id":         track.item_id,
            "item_class":      YOLO_CLASSES_OF_INTEREST.get(track.item_class, "unknown"),
            "person_id":       track.person_id,
            "timestamp":       track.alert_time,
            "confidence":      round(track.confidence_score * 100, 1),
            "zone":            track.concealment_zone,
        }
        self.alert_log.append(record)
        logger.warning(
            f"THEFT_SUSPECTED | item={record['item_class']} (id={record['item_id']}) "
            f"| person={record['person_id']} | zone={record['zone']} "
            f"| confidence={record['confidence']}%"
        )
        if SOUND_AVAILABLE:
            try:
                winsound.Beep(2500, 200)
                time.sleep(0.05)
                winsound.Beep(2500, 200)
            except Exception:
                pass


STATE_COLORS = {
    ConcealmentState.VISIBLE:         (0, 200, 0),
    ConcealmentState.IN_HAND:         (0, 200, 255),
    ConcealmentState.BEING_CONCEALED: (0, 100, 255),
    ConcealmentState.CONCEALED:       (0, 40, 200),
    ConcealmentState.THEFT_SUSPECTED: (0, 0, 255),
    ConcealmentState.CLEARED:         (140, 140, 140),
}

STATE_LABELS = {
    ConcealmentState.VISIBLE:         "VISIBLE",
    ConcealmentState.IN_HAND:         "IN HAND",
    ConcealmentState.BEING_CONCEALED: "CONCEALING",
    ConcealmentState.CONCEALED:       "CONCEALED",
    ConcealmentState.THEFT_SUSPECTED: "THEFT ALERT",
    ConcealmentState.CLEARED:         "CLEARED",
}


def draw_zones(frame, person_box, alpha=0.18):
    overlay = frame.copy()
    zones = person_zone_rects(person_box)
    zone_colors = {
        "left_pocket":  (200, 100, 0),
        "right_pocket": (200, 100, 0),
        "torso_jacket": (0,  100, 200),
        "waistband":    (0,  200, 200),
        "backpack_est": (100, 0,  200),
    }
    for name, rect in zones.items():
        color = zone_colors.get(name, (180, 180, 180))
        cv2.rectangle(overlay, (rect[0], rect[1]), (rect[2], rect[3]), color, -1)
        cv2.putText(overlay, name, (rect[0]+2, rect[1]+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_trajectory(frame, track: ItemTrack):
    pts = list(track.trajectory)
    color = STATE_COLORS.get(track.state, (200, 200, 200))
    for i in range(1, len(pts)):
        cv2.line(frame,
                 (int(pts[i-1][0]), int(pts[i-1][1])),
                 (int(pts[i][0]),   int(pts[i][1])),
                 color, 2)


def draw_alert_panel(frame, alerts: list):
    if not alerts:
        return
    panel_x, panel_y = 10, frame.shape[0] - 30 * len(alerts) - 10
    for i, alert in enumerate(alerts[-5:]):
        ts = time.strftime("%H:%M:%S", time.localtime(alert["timestamp"]))
        text = (f"[{ts}] THEFT | Person {alert['person_id']} "
                f"| {alert['item_class']} | Zone: {alert['zone']} "
                f"| {alert['confidence']}%")
        y = panel_y + i * 28
        cv2.rectangle(frame, (panel_x - 4, y - 18), (frame.shape[1] - 10, y + 8),
                      (0, 0, 80), -1)
        cv2.putText(frame, text, (panel_x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 80, 255), 1)


class VisionGuardEngine:
    def __init__(self, source=0):
        print("[VisionGuard] Loading detection models ...")
        self.model = YOLO("yolov8n.pt")
        self.pose_model = None
        try:
            self.pose_model = YOLO("yolov8n-pose.pt")
            print("[VisionGuard] Pose model loaded — wrist keypoints active.")
        except Exception:
            print("[VisionGuard] Pose model not available; using bbox-based hand estimation.")

        self.cap = cv2.VideoCapture(source)
        self.sm  = ConceaImentStateMachine()
        self.known_item_ids: set = set()

    def _estimate_hand_boxes(self, person_box, pose_keypoints=None) -> list:
        hand_boxes = []
        x1, y1, x2, y2 = person_box
        w, h = x2 - x1, y2 - y1

        if pose_keypoints is not None:
            try:
                for wrist_idx in [9, 10]:
                    kp = pose_keypoints[wrist_idx]
                    if len(kp) >= 3 and kp[2] > 0.4:
                        wx, wy = int(kp[0]), int(kp[1])
                        pad = int(w * 0.12)
                        hand_boxes.append((wx-pad, wy-pad, wx+pad, wy+pad))
            except (IndexError, TypeError):
                pass

        if not hand_boxes:
            hand_h = int(h * 0.15)
            hand_w = int(w * 0.30)
            mid_y  = int(y1 + h * 0.65)
            hand_boxes = [
                (int(x1),          mid_y, int(x1 + hand_w), mid_y + hand_h),
                (int(x2 - hand_w), mid_y, int(x2),           mid_y + hand_h),
            ]
        return hand_boxes

    def run(self):
        print("[VisionGuard] Camera active. Press Q to quit.")
        frame_idx = 0

        while self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok:
                break
            frame_idx += 1
            current_time = time.time()

            det_results = self.model.track(
                frame, persist=True,
                classes=list(YOLO_CLASSES_OF_INTEREST.keys()),
                verbose=False,
            )

            pose_results = None
            if self.pose_model is not None:
                pose_results = self.pose_model(frame, verbose=False)

            people: list  = []
            items:  list  = []

            if det_results and det_results[0].boxes.id is not None:
                boxes  = det_results[0].boxes.xyxy.cpu().numpy()
                ids    = det_results[0].boxes.id.cpu().numpy().astype(int)
                clss   = det_results[0].boxes.cls.cpu().numpy().astype(int)
                confs  = det_results[0].boxes.conf.cpu().numpy()

                for box, tid, cls, conf in zip(boxes, ids, clss, confs):
                    if cls == PERSON_CLASS:
                        people.append((tuple(box), tid))
                    elif cls in ITEM_CLASSES or cls in CONTAINER_CLASSES:
                        items.append((tuple(box), tid, cls, float(conf)))

            def nearest_person(item_cx, item_cy):
                best_pid, best_box, best_dist = None, None, float("inf")
                for p_box, p_id in people:
                    pcx = (p_box[0] + p_box[2]) / 2
                    pcy = (p_box[1] + p_box[3]) / 2
                    d = ((item_cx - pcx)**2 + (item_cy - pcy)**2) ** 0.5
                    if d < best_dist:
                        best_dist, best_pid, best_box = d, p_id, p_box
                return best_pid, best_box

            pose_kp_map = {}
            if pose_results and pose_results[0].keypoints is not None:
                kp_data = pose_results[0].keypoints.data.cpu().numpy()
                for idx, kps in enumerate(kp_data):
                    pose_kp_map[idx] = kps

            seen_item_ids = set()

            for p_box, p_id in people:
                draw_zones(frame, p_box)

            for (i_box, i_id, i_cls, i_conf) in items:
                seen_item_ids.add(i_id)
                icx = (i_box[0] + i_box[2]) / 2
                icy = (i_box[1] + i_box[3]) / 2

                pid, p_box = nearest_person(icx, icy)

                hand_boxes = []
                if p_box is not None:
                    pose_kps = pose_kp_map.get(
                        next((i for i, (pb, _) in enumerate(people) if pb == p_box), None)
                    )
                    hand_boxes = self._estimate_hand_boxes(p_box, pose_kps)

                state = self.sm.update(
                    item_id=i_id,
                    item_class=i_cls,
                    item_box=i_box,
                    item_conf=i_conf,
                    person_id=pid,
                    person_box=p_box,
                    hand_boxes=hand_boxes,
                    current_time=current_time,
                )

                track = self.sm.tracks.get(i_id)
                if track:
                    draw_trajectory(frame, track)

                color = STATE_COLORS.get(state, (200, 200, 200))
                label_text = (f"{YOLO_CLASSES_OF_INTEREST.get(i_cls,'item')} "
                              f"id={i_id} [{STATE_LABELS.get(state, '?')}]")
                cv2.rectangle(frame,
                              (int(i_box[0]), int(i_box[1])),
                              (int(i_box[2]), int(i_box[3])),
                              color, 2)
                cv2.putText(frame, label_text,
                            (int(i_box[0]), int(i_box[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

                if state == ConcealmentState.THEFT_SUSPECTED:
                    overlay = frame.copy()
                    cv2.rectangle(overlay,
                                  (int(i_box[0])-10, int(i_box[1])-10),
                                  (int(i_box[2])+10, int(i_box[3])+10),
                                  (0, 0, 255), -1)
                    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

            for prev_id in list(self.sm.tracks.keys()):
                if prev_id not in seen_item_ids:
                    self.sm.mark_item_missing(prev_id, current_time)

            for p_box, p_id in people:
                cv2.rectangle(frame,
                              (int(p_box[0]), int(p_box[1])),
                              (int(p_box[2]), int(p_box[3])),
                              (200, 200, 200), 1)
                cv2.putText(frame, f"Person {p_id}",
                            (int(p_box[0]), int(p_box[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

            cv2.rectangle(frame,
                          (HIGH_THEFT_ZONE[0], HIGH_THEFT_ZONE[1]),
                          (HIGH_THEFT_ZONE[2], HIGH_THEFT_ZONE[3]),
                          (255, 80, 0), 2)
            cv2.putText(frame, "AISLE: HIGH-THEFT",
                        (HIGH_THEFT_ZONE[0], HIGH_THEFT_ZONE[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 80, 0), 1)

            cv2.rectangle(frame,
                          (CHECKOUT_ZONE[0], CHECKOUT_ZONE[1]),
                          (CHECKOUT_ZONE[2], CHECKOUT_ZONE[3]),
                          (0, 220, 0), 2)
            cv2.putText(frame, "SELF-CHECKOUT",
                        (CHECKOUT_ZONE[0], CHECKOUT_ZONE[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)

            draw_alert_panel(frame, self.sm.alert_log)

            cv2.putText(frame, "VisionGuard Concealment Engine",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(frame, f"Tracking {len(self.sm.tracks)} items | "
                               f"Alerts: {len(self.sm.alert_log)}",
                        (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

            cv2.imshow("VisionGuard", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.cap.release()
        cv2.destroyAllWindows()
        print(f"[VisionGuard] Session ended. Total alerts: {len(self.sm.alert_log)}")
        for alert in self.sm.alert_log:
            print(alert)


if __name__ == "__main__":
    engine = VisionGuardEngine(source=0)
    engine.run()