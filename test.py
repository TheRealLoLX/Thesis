import cv2, mediapipe as mp, numpy as np, time, sys, serial
from serial.tools import list_ports

# -------- soros kapcsolat --------
COM_PORT = 'COM6'   # <-- állítsd be a saját Arduinód portját
BAUD = 115200

def open_serial(preferred=COM_PORT, baud=BAUD, timeout=0):
    try:
        return serial.Serial(preferred, baud, timeout=timeout)
    except Exception as e:
        print(f"[INFO] {preferred} nem elérhető: {e}")
    for p in list_ports.comports():
        try:
            print(f"[INFO] próbálom {p.device}")
            return serial.Serial(p.device, baud, timeout=timeout)
        except Exception:
            pass
    raise RuntimeError("Nincs elérhető soros port.")

ser = open_serial()

# -------- MediaPipe --------
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7,
                       max_num_hands=2)
cap = cv2.VideoCapture(0)

# -------- RC csatornák --------
RC_MIN, RC_MID, RC_MAX = 1000, 1500, 2000
ROLL, PITCH, THROTTLE, YAW = 0,1,2,3
rc = [RC_MID, RC_MID, 1200, RC_MID, RC_MID, RC_MID, RC_MID, RC_MID]
rc_target = rc.copy()

THR_STEP = 10
THR_MIN, THR_MAX = 1050, 1900
ROLL_DELTA = 350

ALPHA, THR_ALPHA, DEADBAND = 0.35, 0.25, 20
SEND_RATE_HZ = 20
last_send = 0.0

current_action = "Hover"

def send_rc():
    """RC értékek küldése + emberi olvasható kiírás"""
    global last_send, current_action
    if time.time()-last_send >= 1.0/SEND_RATE_HZ:
        line = " ".join(map(str, rc)) + "\n"
        ser.write(line.encode())
        last_send = time.time()
        # Szépített kiírás
        sys.stdout.write(
            f"\r→ {current_action:<20} | ROLL:{rc[ROLL]}  THR:{rc[THROTTLE]}  PITCH:{rc[PITCH]}  YAW:{rc[YAW]}   "
        )
        sys.stdout.flush()

def ema(prev, target, a): return int(prev + a*(target - prev))
def deadband_mid(v, mid=RC_MID, db=DEADBAND): return mid if abs(v-mid)<=db else v

def classify(hand, label):
    """Fist / Palm / Peace felismerés"""
    t=[8,12,16,20]
    f=[hand.landmark[i].y<hand.landmark[i-2].y for i in t]
    tip,ip=hand.landmark[4].x,hand.landmark[3].x
    thumb=(tip<ip) if label=="Right" else (tip>ip)
    if all(f) and thumb: return "Palm"
    if not any(f) and not thumb: return "Fist"
    if f[0] and f[1] and not f[2] and not f[3]: return "Peace"
    return "Unknown"

while cap.isOpened():
    ok, frame = cap.read()
    if not ok: break
    frame=cv2.flip(frame,1)
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    res=hands.process(rgb)

    # alap: lebegés
    rc_target[ROLL]=rc_target[PITCH]=rc_target[YAW]=RC_MID
    action = "Hover"
    left=right=None; lg=rg=None

    if res.multi_hand_landmarks:
        handed=getattr(res,"multi_handedness",[])
        for i,h in enumerate(res.multi_hand_landmarks):
            try: lbl=handed[i].classification[0].label
            except: continue
            mp_draw.draw_landmarks(frame,h,mp_hands.HAND_CONNECTIONS)
            g=classify(h,lbl)
            if lbl=="Left": left,lg=h,g
            else: right,rg=h,g

    # két kéz
    if left and right:
        if lg=="Palm" and rg=="Palm":
            rc_target[ROLL]=min(RC_MID+ROLL_DELTA,RC_MAX)
            action = "ROLL RIGHT (2xPalm)"
        elif lg=="Peace" and rg=="Peace":
            rc_target[ROLL]=max(RC_MID-ROLL_DELTA,RC_MIN)
            action = "ROLL LEFT (2xPeace)"
        else:
            action = "Hover"

    # egy kéz
    elif left or right:
        g=lg if left else rg
        if g=="Palm":
            rc_target[THROTTLE]=min(rc_target[THROTTLE]+THR_STEP,THR_MAX)
            action = "ASCEND (Palm)"
        elif g=="Peace":
            rc_target[THROTTLE]=max(rc_target[THROTTLE]-THR_STEP,THR_MIN)
            action = "DESCEND (Peace)"
        elif g=="Fist":
            action = "Hover (Fist)"
        else:
            action = "Hover"

    else:
        action = "Hover (no hands)"

    current_action = action

    # szűrés + küldés
    rc[ROLL]=ema(rc[ROLL],deadband_mid(rc_target[ROLL]),ALPHA)
    rc[PITCH]=ema(rc[PITCH],deadband_mid(rc_target[PITCH]),ALPHA)
    rc[YAW]=ema(rc[YAW],deadband_mid(rc_target[YAW]),ALPHA)
    rc[THROTTLE]=ema(rc[THROTTLE],rc_target[THROTTLE],THR_ALPHA)
    rc[THROTTLE]=int(np.clip(rc[THROTTLE],THR_MIN,THR_MAX))

    send_rc()

    # HUD a képen
    cv2.putText(frame, f"Action: {action}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.putText(frame,
        f"ROLL:{rc[ROLL]}  THR:{rc[THROTTLE]}",
        (20, frame.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("Gesture Control (Fist/Palm/Peace)", frame)
    if cv2.waitKey(1)&0xFF==ord('q'): break

cap.release(); ser.close(); cv2.destroyAllWindows()
