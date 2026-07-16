import gymnasium as gym
from gymnasium import spaces
import cv2
import dxcam
import numpy as np
import pyautogui
import pygetwindow as gw
import time
from concurrent.futures import ThreadPoolExecutor


cv2.setNumThreads(2)

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False



class slitherenv(gym.Env):
    def __init__(self):
        super().__init__()
        self.window = gw.getWindowsWithTitle("slither.io")[0]
        self.camera = dxcam.create(output_color="BGR")
        self.camera.start(
            region=(
                self.window.left,
                self.window.top,
                self.window.right,
                self.window.bottom,
            )
        )
        self.observation_space = spaces.Box(
            low = -1000,
            high = 1000,
            shape = (257,),
            dtype = np.float32
        )
        self.action_space = spaces.Discrete(10)
        self.step_count = 0
        self.last_time = time.perf_counter()
        self.current_angle = np.random.uniform(0, 2 * np.pi)
        H = self.window.bottom - self.window.top
        self.mask_x1 = 0
        self.mask_y1 = H - 50
        self.mask_x2 = 145
        self.mask_y2 = H
        self.boost = False
        self.previous_gray_crop = None
        self.needs_restart = False
        self.executor = ThreadPoolExecutor(max_workers=4)



    def food(self, frame, hsv):
        height, width = frame.shape[:2]
        center_x = width // 2
        center_y = height // 2
        min_distance = float("inf")
        foods = []
        distances = []
        lower_food = np.array([0, 80, 65])
        upper_food = np.array([179, 255, 255])
        food_mask = cv2.inRange(
            hsv,
            lower_food,
            upper_food
        )
        cv2.rectangle(food_mask, (width - 220, height - 220), (width, height), 0, -1)
        cv2.rectangle(food_mask, (width - 350, 0), (width, 262), 0, -1)
        cv2.rectangle(food_mask, (self.mask_x1, self.mask_y1), (self.mask_x2, self.mask_y2), 0, -1)
        contours, _ = cv2.findContours(food_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            M = cv2.moments(c)
            if 2 < M['m00'] < 400:
                perimeter = cv2.arcLength(c, True)
                if perimeter == 0: continue
                area = M['m00']
                circularity = (4 * np.pi * area) / (perimeter ** 2)
                if circularity > 0.65:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    distance = np.sqrt(
                        (cx - center_x) ** 2 +
                        (cy - center_y) ** 2
                    )
                    if distance < min_distance:
                        min_distance = distance
                    distances.append(distance)
                    foods.append([cx, cy])
        if min_distance == float("inf"):
            min_distance = None
        return foods, min_distance, center_x, center_y



    def food_score(self, foods, center_x, center_y):
        sector_scores = np.zeros(64)
        for food in foods:
            dx = food[0] - center_x
            dy = center_y - food[1]
            distance = np.sqrt(dx * dx + dy * dy)
            angle = np.arctan2(dy, dx)
            angle = (angle + 2 * np.pi) % (2 * np.pi)
            sector = int(angle / (np.pi / 32))
            score = 150 / (distance + 1)
            sector_scores[sector] += score
        return sector_scores

    def dfood(self, frame, hsv):
        dfoods = []
        height, width = frame.shape[:2]
        lower_dfood = np.array([0, 35, 75])
        upper_dfood = np.array([179, 255, 255])
        dfood_mask = cv2.inRange(
            hsv,
            lower_dfood,
            upper_dfood
        )
        cv2.rectangle(dfood_mask, (width - 220, height - 220), (width, height), 0, -1)
        cv2.rectangle(dfood_mask, (width - 350, 0), (width, 262), 0, -1)
        cv2.rectangle(dfood_mask, (self.mask_x1, self.mask_y1), (self.mask_x2, self.mask_y2), 0, -1)
        contours, hierarchy = cv2.findContours(dfood_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            M = cv2.moments(c)
            if 400 < M['m00'] < 2000:
                perimeter = cv2.arcLength(c, True)
                if perimeter == 0: continue
                area = M['m00']
                circularity = (4 * np.pi * area) / (perimeter ** 2)
                if circularity > 0.65:
                    for point in c[::10]:
                        px = point[0][0]
                        py = point[0][1]
                        dfoods.append([px, py])
        return dfoods



    def dfood_score(self, dfoods, center_x, center_y):
        sector_scores = np.zeros(64)
        for dfood in dfoods:
            dx = dfood[0] - center_x
            dy = center_y - dfood[1]
            distance = np.sqrt(dx * dx + dy * dy)
            angle = np.arctan2(dy, dx)
            angle = (angle + 2 * np.pi) % (2 * np.pi)
            sector = int(angle / (np.pi / 32))
            score = 1100 / (distance + 1)
            sector_scores[sector] += score
        return sector_scores

    def threat(self, frame, hsv, gray):
        height, width = frame.shape[:2]
        center_x = width // 2
        center_y = height // 2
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
        lower_red1 = np.array([0, 180, 70])
        upper_red1 = np.array([3, 255, 140])
        lower_red2 = np.array([175, 180, 70])
        upper_red2 = np.array([179, 255, 140])
        wall_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        wall_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        wall_mask = cv2.bitwise_or(wall_mask1, wall_mask2)
        threat_mask = cv2.bitwise_or(threat_mask, wall_mask)
        threats = []
        kernel = np.ones((3, 3), np.uint8)
        threat_mask = cv2.morphologyEx(threat_mask, cv2.MORPH_CLOSE, kernel)
        cv2.rectangle(threat_mask, (width - 220, height - 220), (width, height), 0, -1)
        cv2.rectangle(threat_mask, (width - 350, 0), (width, 262), 0, -1)
        cv2.rectangle(threat_mask, (self.mask_x1, self.mask_y1), (self.mask_x2, self.mask_y2), 0, -1)
        small_mask = cv2.resize(
            threat_mask,
            None,
            fx=0.5,
            fy=0.5,
            interpolation=cv2.INTER_NEAREST
        )
        dist = cv2.distanceTransform(
            small_mask,
            cv2.DIST_L2,
            5
        )
        small_core = (dist > 3.5).astype(np.uint8) * 255
        core_mask = cv2.resize(
            small_core,
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )
        contours, hierarchy = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            M = cv2.moments(c)
            if M['m00'] > 4000:
                inside = cv2.pointPolygonTest(c, (center_x, center_y), False)
                if inside >= 0:
                    continue
                for point in c[::6]:
                    px = point[0][0]
                    py = point[0][1]
                    threats.append([px, py])
        return threats



    def threat_score(self, threats, center_x, center_y):
        max_distance = np.sqrt(center_x * center_x + center_y * center_y)
        sector_scores = np.zeros(64)
        threat_distances = np.full(64, np.inf)
        for threat in threats:
            dx = threat[0] - center_x
            dy = center_y - threat[1]
            distance = np.sqrt(dx * dx + dy * dy)
            angle = np.arctan2(dy, dx)
            angle = (angle + 2 * np.pi) % (2 * np.pi)
            sector = int(angle / (np.pi / 32))
            threat_distances[sector] = min(threat_distances[sector], distance)
        for s in range(64):
            if np.isfinite(threat_distances[s]):
                distance = threat_distances[s]
                score = 20*(1-distance/max_distance)
                score = max(0, score)
                sector_scores[s] -= score
        return sector_scores



    def wall(self,frame, hsv):
        wall = []
        height, width = frame.shape[:2]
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
        cv2.rectangle(wall_mask, (width - 220, height - 220), (width, height), 0, -1)
        cv2.rectangle(wall_mask, (width - 350, 0), (width, 262), 0, -1)
        cv2.rectangle(wall_mask, (self.mask_x1, self.mask_y1), (self.mask_x2, self.mask_y2), 0, -1)
        contours, hierarchy = cv2.findContours(wall_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            M = cv2.moments(c)
            if M['m00'] > 10000:
                for point in c:
                    px = point[0][0]
                    py = point[0][1]
                    wall.append([px, py])
        return wall



    def wall_score(self, wall, center_x, center_y):
        sector_scores = np.zeros(64)
        wall_distances = np.full(64, np.inf)
        for w in wall:
            dx = w[0] - center_x
            dy = center_y - w[1]
            distance = np.sqrt(dx * dx + dy * dy)
            angle = np.arctan2(dy, dx)
            angle = (angle + 2 * np.pi) % (2 * np.pi)
            sector = int(angle / (np.pi / 32))
            wall_distances[sector] = min(wall_distances[sector], distance)
        for s in range(64):
            if np.isfinite(wall_distances[s]):
                score = 0
                sector_scores[s] -= score
        return sector_scores



    def get_observation(self, raw_frame):
        hsv = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
        food_future = self.executor.submit(
            self.food, raw_frame, hsv
        )

        dfood_future = self.executor.submit(
            self.dfood, raw_frame, hsv
        )

        threat_future = self.executor.submit(
            self.threat, raw_frame, hsv, gray
        )

        wall_future = self.executor.submit(
            self.wall, raw_frame, hsv
        )

        foods, min_distance, center_x, center_y = food_future.result()
        dfoods = dfood_future.result()
        threats = threat_future.result()
        walls = wall_future.result()
        food_scores = self.food_score(foods, center_x, center_y)
        dfood_scores = self.dfood_score(dfoods, center_x, center_y)
        threat_scores = self.threat_score(threats, center_x, center_y)
        wall_scores = self.wall_score(walls, center_x, center_y)
        snake_sector = int(
            self.current_angle /
            (2 * np.pi / 64)
        ) % 64
        food_scores = np.roll(food_scores, -snake_sector)
        dfood_scores = np.roll(dfood_scores, -snake_sector)
        threat_scores = np.roll(threat_scores, -snake_sector)
        wall_scores = np.roll(wall_scores, -snake_sector)
        obs = np.concatenate([
            food_scores,
            dfood_scores,
            threat_scores,
            wall_scores,
            [1.0 if self.boost else 0.0],
        ]).astype(np.float32)
        return obs



    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.previous_gray_crop = None
        if self.needs_restart:
            time.sleep(3.6)
            pyautogui.click(
                self.window.left + (self.window.right - self.window.left) // 2,
                self.window.top + (self.window.bottom - self.window.top) // 2
            )
            time.sleep(1.2)
        self.needs_restart = False
        raw_frame = None
        while raw_frame is None:
            raw_frame = self.camera.get_latest_frame()
        self.step_count = 0
        self.boost = False
        self.current_angle = np.random.uniform(0, 2 * np.pi)
        self.previous_gray_crop = None
        obs = self.get_observation(raw_frame)
        return obs ,{}



    def step(self, action):
        self.step_count += 1
        self.boost = False
        turn = np.deg2rad(6)
        if action >= 5:
            self.boost = True
            action -= 5
        if action == 0:
            self.current_angle -= 2 * turn
        elif action == 1:
            self.current_angle -= turn
        elif action == 2:
            pass
        elif action == 3:
            self.current_angle += turn
        elif action == 4:
            self.current_angle += 2 * turn

        self.current_angle %= 2 * np.pi
        vx = np.cos(self.current_angle)
        vy = np.sin(self.current_angle)
        LOOKAHEAD = 300
        mouse_x = self.window.left + (self.window.right - self.window.left)//2 + vx * LOOKAHEAD
        mouse_y = self.window.top + (self.window.bottom - self.window.top)//2 - vy * LOOKAHEAD
        reward = 0
        pyautogui.moveTo(mouse_x, mouse_y, duration=0)
        if self.boost:
            pyautogui.mouseDown(button='left', x=mouse_x, y=mouse_y)
            reward -= 15
        else:
            pyautogui.mouseUp(button='left', x=mouse_x, y=mouse_y)
        raw_frame = None
        while raw_frame is None:
            raw_frame = self.camera.get_latest_frame()
        hsv = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
        food_future = self.executor.submit(
            self.food, raw_frame, hsv
        )

        dfood_future = self.executor.submit(
            self.dfood, raw_frame, hsv
        )

        threat_future = self.executor.submit(
            self.threat, raw_frame, hsv, gray
        )

        wall_future = self.executor.submit(
            self.wall, raw_frame, hsv
        )

        foods, min_distance, center_x, center_y = food_future.result()
        dfoods = dfood_future.result()
        threats = threat_future.result()
        walls = wall_future.result()
        snake_sector = int(
            self.current_angle /
            (2 * np.pi / 64)
        ) % 64
        food_sector_scores = self.food_score(foods, center_x, center_y)
        threat_sector_scores = self.threat_score(threats, center_x, center_y)
        dfood_sector_scores = self.dfood_score(dfoods, center_x, center_y)
        wall_sector_scores = self.wall_score(walls, center_x, center_y)
        food_sector_scores = np.roll(food_sector_scores, -snake_sector)
        dfood_sector_scores = np.roll(dfood_sector_scores, -snake_sector)
        threat_sector_scores = np.roll(threat_sector_scores, -snake_sector)
        wall_sector_scores = np.roll(wall_sector_scores, -snake_sector)
        reward += (
                2.0 * food_sector_scores[0]
                + 1.6 * food_sector_scores[1]
                + 1.6 * food_sector_scores[-1]
                + 0.8 * food_sector_scores[2]
                + 0.8 * food_sector_scores[-2]
        )
        reward += (
                1.0 * threat_sector_scores[0]
                + 0.8 * threat_sector_scores[1]
                + 0.8 * threat_sector_scores[-1]
                + 0.4 * threat_sector_scores[2]
                + 0.4 * threat_sector_scores[-2]
        )
        reward += (
                1.0 * dfood_sector_scores[0]
                + 0.8 * dfood_sector_scores[1]
                + 0.8 * dfood_sector_scores[-1]
                + 0.4 * dfood_sector_scores[2]
                + 0.4 * dfood_sector_scores[-2]
        )
        reward += 0.01
        if min_distance is not None and min_distance <= 40:
            reward += 50
        if self.step_count % 3 == 0:
            done = self.is_dead(raw_frame)
        else:
            done = False
        if done:
            reward -= 500
        terminated = done
        truncated = False
        if done:
            pyautogui.mouseUp(button='left')
            self.needs_restart = True
        obs = np.concatenate([
            food_sector_scores,
            dfood_sector_scores,
            threat_sector_scores,
            wall_sector_scores,
            [1.0 if self.boost else 0.0],
        ]).astype(np.float32)
        reward /= 1000.0
        return obs, reward, terminated, truncated, {}



    def is_dead(self, frame):
        height, width = frame.shape[:2]
        center_x = width // 2
        center_y = height // 2
        CROP_W = 1000
        CROP_H = 700
        x1 = center_x - CROP_W // 2
        x2 = center_x + CROP_W // 2
        y1 = center_y - CROP_H // 2
        y2 = center_y + CROP_H // 2
        large_crop = frame[y1:y2, x1:x2]
        small_crop = cv2.resize(
            large_crop,
            (160, 112),
            interpolation=cv2.INTER_AREA
        )
        gray_crop = cv2.cvtColor(small_crop, cv2.COLOR_BGR2GRAY)
        if self.previous_gray_crop is None:
            self.previous_gray_crop = gray_crop.copy()
            return False
        flow = cv2.calcOpticalFlowFarneback(
            self.previous_gray_crop,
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
        self.previous_gray_crop = gray_crop.copy()
        dx = flow[:, :, 0]
        dy = flow[:, :, 1]
        magnitude = np.sqrt(dx ** 2 + dy ** 2)
        motionless = magnitude < 0.3
        motionless_ratio = np.mean(motionless)
        return motionless_ratio > 0.4