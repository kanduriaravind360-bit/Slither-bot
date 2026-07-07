import cv2
import dxcam
import numpy as np
import pyautogui
import pytesseract
import pygetwindow as gw
import time
import threading

window = gw.getWindowsWithTitle("slither.io")[0]
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
pyautogui.PAUSE = 0.0
monitor_box = {
    "top": window.top,
    "left": window.left,
    "width": window.width,
    "height": window.height,
}
W = monitor_box["width"]
H = monitor_box["height"]
mask_x1 = 0
mask_y1 = H - 50
mask_x2 = 145
mask_y2 = H
length_x1 = 104
length_y1 = H - 50
length_x2 = 170
length_y2 = H - 27
capture_center_x = monitor_box["width"] // 2
capture_center_y = monitor_box["height"] // 2

def food(frame, hsv):
    foods = []
    lower_food = np.array([0, 80, 65])
    upper_food = np.array([179, 255, 255])
    food_mask = cv2.inRange(
        hsv,
        lower_food,
        upper_food
    )
    cv2.rectangle(food_mask, (W - 220, H - 220), (W, H), 0, -1)
    cv2.rectangle(food_mask, (W - 350, 0), (W, 250), 0, -1)
    cv2.rectangle(food_mask, (mask_x1, mask_y1), (mask_x2, mask_y2), 0, -1)
    contours, _ = cv2.findContours(food_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        M = cv2.moments(c)
        if 2< M['m00'] < 400:
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0: continue
            area = M['m00']
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            if circularity > 0.75:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                foods.append([cx, cy])
                cv2.circle(frame, (cx, cy), 7, (0, 255, 0), -1)
    return foods

def dfood(frame, hsv):
    dfoods = []
    lower_vibrant = np.array([0, 30, 80])
    upper_vibrant = np.array([179, 255, 255])
    dfood_mask = cv2.inRange(hsv, lower_vibrant, upper_vibrant)
    cv2.rectangle(dfood_mask, (W - 220, H - 220), (W, H), 0, -1)
    cv2.rectangle(dfood_mask, (W - 350, 0), (W, 250), 0, -1)
    cv2.rectangle(dfood_mask, (mask_x1, mask_y1), (mask_x2, mask_y2), 0, -1)
    dist = cv2.distanceTransform(
        dfood_mask,
        cv2.DIST_L2,
        5
    )
    core_mask = (dist > 7.0).astype(np.uint8) * 255
    cv2.imshow("c", core_mask)
    contours, hierarchy = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        M = cv2.moments(c)
        if 400 < M['m00'] < 1500:
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0: continue
            area = M['m00']
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            if circularity > 0.65:
                for point in c[::10]:
                    px = point[0][0]
                    py = point[0][1]
                    dfoods.append([px, py])
                cv2.drawContours(frame, [c], -1, (255, 0, 0), 3)
    return dfoods


def threat(frame, hsv, gray):
    _, gray_mask = cv2.threshold(gray, 55, 255, cv2.THRESH_BINARY)
    s = hsv[:, :, 1]
    _, sat_mask = cv2.threshold(s, 40, 255, cv2.THRESH_BINARY_INV)
    threat_mask = cv2.bitwise_or(
        gray_mask,
        sat_mask
    )
    lower_purple = np.array([120, 40, 15])
    upper_purple = np.array([145, 255, 220])

    purple_mask = cv2.inRange(
        hsv,
        lower_purple,
        upper_purple
    )

    threat_mask = cv2.bitwise_or(
        threat_mask,
        purple_mask
    )
    lower_blue = np.array([115, 160, 100])
    upper_blue = np.array([125, 255, 255])

    blue_mask = cv2.inRange(
        hsv,
        lower_blue,
        upper_blue
    )

    threat_mask = cv2.bitwise_or(
        threat_mask,
        blue_mask
    )
    threats = []
    kernel = np.ones((3, 3), np.uint8)
    threat_mask = cv2.morphologyEx(threat_mask, cv2.MORPH_CLOSE, kernel)
    cv2.rectangle(threat_mask, (W - 220, H - 220), (W, H), 0, -1)
    cv2.rectangle(threat_mask, (W - 350, 0), (W, 250), 0, -1)
    cv2.rectangle(threat_mask, (mask_x1, mask_y1), (mask_x2, mask_y2), 0, -1)
    dist = cv2.distanceTransform(
        threat_mask,
        cv2.DIST_L2,
        5
    )
    core_mask = (dist > 7.0).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        inside = cv2.pointPolygonTest(c, (capture_center_x, capture_center_y), False)
        if inside >= 0:
            cv2.drawContours(frame, [c], -1, (255, 255, 255), 3)
            continue
        M = cv2.moments(c)
        if M['m00'] > 3500:
            for point in c[::50]:
                px = point[0][0]
                py = point[0][1]
                threats.append([px, py])
                cv2.drawContours(frame, [c], -1, (0, 0, 255), 3)
    return threats

def wall(frame, hsv):
    wall = []
    lower_red1 = np.array([0, 180, 70])
    upper_red1 = np.array([3, 255, 140])
    lower_red2 = np.array([175, 180, 70])
    upper_red2 = np.array([179, 255, 140])
    wall_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    wall_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    wall_mask = cv2.bitwise_or(
        wall_mask1,
        wall_mask2
    )
    cv2.rectangle(wall_mask, (W - 220, H - 220), (W, H), 0, -1)
    cv2.rectangle(wall_mask, (W - 350, 0), (W, 250), 0, -1)
    cv2.rectangle(wall_mask, (mask_x1, mask_y1), (mask_x2, mask_y2), 0, -1)
    contours, hierarchy = cv2.findContours(wall_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        M = cv2.moments(c)
        if M['m00'] > 10000:
            cv2.drawContours(frame, [c], -1, (0, 255, 255), 5)
            for point in c:
                px = point[0][0]
                py = point[0][1]
                wall.append([px, py])
    return wall

def get_sector_scores(foods, dfoods, threats, wall):
    sector_scores = [0.0] * 64
    for food in foods:
        dx = food[0] - capture_center_x
        dy = capture_center_y - food[1]
        distance = np.sqrt(dx*dx + dy*dy)
        angle = np.arctan2(dy, dx)
        angle = (angle + 2*np.pi) % (2*np.pi)
        sector = int(angle / (np.pi/32))
        score = 100 / (distance + 1)
        sector_scores[sector] += score
        sector_scores[(sector - 1) % 64] += score * 0.5
        sector_scores[(sector + 1) % 64] += score * 0.5
        sector_scores[(sector - 2) % 64] += score * 0.25
        sector_scores[(sector + 2) % 64] += score * 0.25
    threat_distances = np.full(64, np.inf)
    for threat in threats:
        dx = threat[0] - capture_center_x
        dy = capture_center_y - threat[1]
        distance = np.sqrt(dx*dx + dy*dy)
        angle = np.arctan2(dy, dx)
        angle = (angle + 2*np.pi) % (2*np.pi)
        sector = int(angle / (np.pi/32))
        threat_distances[sector] = min(threat_distances[sector], distance)
    MAX_DISTANCE = np.sqrt(
        capture_center_x ** 2 +
        capture_center_y ** 2
    )
    for s in range(64):
        if np.isfinite(threat_distances[s]):
            distance = threat_distances[s]
            score = 20*(1 - distance / MAX_DISTANCE)
            score = max(0, score)
            sector_scores[s] -= score
    wall_distances = np.full(64, np.inf)
    for w in wall:
        dx = w[0] - capture_center_x
        dy = capture_center_y - w[1]
        distance = np.sqrt(dx * dx + dy * dy)
        angle = np.arctan2(dy, dx)
        angle = (angle + 2 * np.pi) % (2 * np.pi)
        sector = int(angle / (np.pi / 32))
        wall_distances[sector] = min(wall_distances[sector], distance)
    for s in range(64):
        if np.isfinite(wall_distances[s]):
            score = 750 / (wall_distances[s] + 1)
            sector_scores[s] -= score
    for dfood in dfoods:
        dx = dfood[0] - capture_center_x
        dy = capture_center_y - dfood[1]
        distance = np.sqrt(dx*dx + dy*dy)
        angle = np.arctan2(dy, dx)
        angle = (angle + 2 * np.pi) % (2 * np.pi)
        sector = int(angle / (np.pi / 32))
        score = 1500 / (distance + 1)
        sector_scores[sector] += score
        sector_scores[(sector - 1) % 64] += score * 0.45
        sector_scores[(sector + 1) % 64] += score * 0.45
        sector_scores[(sector - 2) % 64] += score * 0.25
        sector_scores[(sector + 2) % 64] += score * 0.25
    return sector_scores

current_length = 0
latest_frame = None
frame_lock = threading.Lock()
for window in gw.getAllWindows():
    if window.title == "slither.io - Brave":
        window.activate()
        break
time.sleep(1)


camera = dxcam.create(output_color="BGR")
camera.start(region=(
    monitor_box["left"],
    monitor_box["top"],
    monitor_box["left"] + monitor_box["width"],
    monitor_box["top"] + monitor_box["height"]
))
cv2.namedWindow("Slither")
previous_gray_crop = None
is_dead = False
while True:
    is_dead = False
    frame = camera.get_latest_frame()
    if frame is None:
        continue
    CROP_W = 1000
    CROP_H = 700

    x1 = capture_center_x - CROP_W // 2
    x2 = capture_center_x + CROP_W // 2
    y1 = capture_center_y - CROP_H // 2
    y2 = capture_center_y + CROP_H // 2

    large_crop = frame[y1:y2, x1:x2]
    small_crop = cv2.resize(
        large_crop,
        (160, 112),
        interpolation=cv2.INTER_AREA
    )

    gray_crop = cv2.cvtColor(
        small_crop,
        cv2.COLOR_BGR2GRAY
    )
    if previous_gray_crop is not None:
        flow = cv2.calcOpticalFlowFarneback(
            previous_gray_crop,
            gray_crop,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0
        )
        dx = flow[:, :, 0]
        dy = flow[:, :, 1]
        magnitude = np.sqrt(dx ** 2 + dy ** 2)
        motionless = magnitude < 0.3
        motionless_ratio = np.mean(motionless)
        is_dead = motionless_ratio > 0.4
    previous_gray_crop = gray_crop.copy()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    with frame_lock:
        latest_frame = frame
    dfood_data = dfood(frame, hsv)
    wall_data = wall(frame, hsv)
    threat_data = threat(frame, hsv, gray)
    foods = food(frame, hsv)
    threats = threat_data
    sector_scores = get_sector_scores(foods, dfood_data, threats, wall_data)
    for sector in range(64):
        angle = (sector + 0.5) * (2 * np.pi / 64)
        x = int(capture_center_x + np.cos(angle) * 300)
        y = int(capture_center_y - np.sin(angle) * 300)
        score = sector_scores[sector]
        if score > 0:
            color = (0, 255, 0)
        elif score < 0:
            color = (0, 0, 255)
        else:
            color = (255, 255, 255)
        cv2.circle(frame, (x, y), 4, color, -1)
        cv2.putText(frame,f"{score:.1f}",(x + 5, y),cv2.FONT_HERSHEY_SIMPLEX,0.3,color,1)
    best_sector = np.argmax(sector_scores)
    current_angle = (best_sector + 0.5) * (np.pi / 32)
    vx = np.cos(current_angle)
    vy = np.sin(current_angle)
    LOOKAHEAD = 300
    mouse_x = window.left + capture_center_x + vx * LOOKAHEAD
    mouse_y = window.top + capture_center_y - vy * LOOKAHEAD
    #pyautogui.moveTo(mouse_x, mouse_y)
    end_x = int(capture_center_x + vx * 200)
    end_y = int(capture_center_y - vy * 200)
    cv2.line(frame,(capture_center_x, capture_center_y),(end_x, end_y),(255, 255, 0),4)
    display = cv2.resize(frame, (1200, 675), interpolation=cv2.INTER_AREA)
    cv2.imshow("Slither", display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break