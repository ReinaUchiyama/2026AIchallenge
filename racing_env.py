import gym
from gym import spaces
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import VecNormalize


class RacingEnv(gym.Env):

    def __init__(self):
        super().__init__()

        # =========================
        # waypoint load
        # =========================
        raw_data = np.loadtxt(
            "maps/traj_mincurv.csv",
            delimiter=",",
            skiprows=1
        )

        raw_data = raw_data[:-1]

        map_origin = np.array([
            89608.61776988552,
            43116.542553572915
        ])

        waypoints = raw_data[:, 1:3]
        curvature = np.abs(raw_data[:, 4])

        # csvのx,y座標
        waypoints = raw_data[:, 1:3]

        # UTM → ローカル座標
        waypoints = waypoints - map_origin

        # 必要ならY反転
        # waypoints[:, 1] *= -1

        self.waypoints = waypoints.astype(np.float32)
        self.curvature = curvature.astype(np.float32)


        #print(
        #    f"Waypoint range:"
        #    f" x[{self.waypoints[:,0].min():.2f}, {self.waypoints[:,0].max():.2f}]"
        #    f" y[{self.waypoints[:,1].min():.2f}, {self.waypoints[:,1].max():.2f}]"
        #)
        

        # =========================
        # environment
        # =========================
        self.max_steps = 15000

        self.env = gym.make(
            "f110_gym:f110-v0",
            map="maps/occupancy_grid_map",
            map_ext=".pgm",
            num_agents=1
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(5,),
            dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=np.array([0.35], dtype=np.float32),
            high=np.array([4.0], dtype=np.float32),
            dtype=np.float32
        )
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        self.step_count = 0
        self.prev_x, self.prev_y = None, None
        self.prev_steering = 0.0

        self.gamma_filtered = 0.0

        # 進捗系の初期化
        self.prev_progress = 0.0
        self.prev_progress_old = 0.0
        self.prev_progress_dist = 0.0

        # 初期姿勢（waypointの進行方向）
        dx = self.waypoints[1, 0] - self.waypoints[0, 0]
        dy = self.waypoints[1, 1] - self.waypoints[0, 1]
        start_yaw = np.arctan2(dy, dx)

        self.prev_lookahead = 1.5
        #print(start_yaw)


        start_idx = np.random.randint(0, len(self.waypoints)//10)
        start_x = self.waypoints[start_idx, 0]
        start_y = self.waypoints[start_idx, 1]


        self.x = start_x
        self.y = start_y
        self.prev_yaw = start_yaw
        self.yaw = start_yaw

        self.stall_count = 0

        self.prev_speed = 0.0

        obs, _, _, _ = self.env.reset(
            np.array([[start_x, start_y, start_yaw]])
        )

        x = obs['poses_x'][0]
        y = obs['poses_y'][0]

        self.prev_x, self.prev_y = x, y

        # 実車位置から最寄りウェイポイントを再計算
        self.prev_progress_dist = 0.0
        self.prev_idx = 0
        self.prev_idx = self.get_nearest_idx(x, y, self.prev_idx)

        # 観測（初期値）
        obs_vector = np.array([
            0.0, 
            0.0,
            0.0,
            0.0,
            0.0,
        ], dtype=np.float32)

        #print("start_x =", start_x)
        #print("start_y =", start_y)

        #print("obs_x =", x)
        #print("obs_y =", y)

        #print("wp0 =", self.waypoints[0])
        #print("wp100 =", self.waypoints[100]) 
        # 
           

        return obs_vector

    def step(self, action):
        reward = 0.0
        done = False

        nearest_idx = self.prev_idx
        n = len(self.waypoints)

        x = self.prev_x
        y = self.prev_y
        yaw = self.prev_yaw


        # =========================
        # 1. action処理
        # =========================
        raw_lookahead = float(action[0])

        alpha = 0.2

        lookahead = (
            (1.0 - alpha) * self.prev_lookahead
            + alpha * raw_lookahead
        )
        #steering = 0.4 * steering
        steering = self.pure_pursuit(
            x,
            y,
            yaw,
            lookahead,
            self.prev_speed
        )

        curvature11 = self.curvature[
            (nearest_idx + 10) % n
        ]

        curvature12 = self.curvature[
            (nearest_idx + 20) % n
        ]

        curvature13 = self.curvature[
            (nearest_idx + 30) % n
        ]

        max_curvature = max(
            curvature11,
            curvature12,
            curvature13
        )

                
        target_speed = min(
            8.33,
            np.sqrt(
                5.5 /
                (max_curvature + 1e-4)
            )
        )

        action_array = np.array([
            [steering, target_speed]
        ])

        # =========================
        # 2. simulator step
        # =========================
        sim_obs, sim_reward, sim_done, sim_info = self.env.step(action_array)
        actual_speed = sim_obs['linear_vels_x'][0]
        self.prev_speed = actual_speed

        actual_speed = sim_obs['linear_vels_x'][0]
        collision = sim_obs['collisions'][0]
        x = sim_obs['poses_x'][0]
        y = sim_obs['poses_y'][0]
        yaw_rate = sim_obs['ang_vels_z'][0]

        done = done or sim_done

        # =========================
        # 3. waypoint tracking
        # =========================
        nearest_idx = self.get_nearest_idx(
            x, y, self.prev_idx
        )
        #target_speed = self.speed_profile[nearest_idx]

        step_progress = (
            nearest_idx - self.prev_idx
        ) % len(self.waypoints)

        reward += 7.0 * step_progress
  
        # =========================
        # 4. track geometry
        # =========================
        curr_pos = self.waypoints[nearest_idx]
        next_pos = self.waypoints[(nearest_idx + 1) % n]

        track_dir = next_pos - curr_pos
        track_dir = track_dir / (np.linalg.norm(track_dir) + 1e-6)

        track_yaw = np.arctan2(track_dir[1], track_dir[0])
        vehicle_yaw = sim_obs['poses_theta'][0]


        # =========================
        # 5. cross track error
        # =========================
        '''
        relative = np.array([x - curr_pos[0], y - curr_pos[1]])
        cross = track_dir[0] * relative[1] - track_dir[1] * relative[0]
        center_error = cross



        if abs(center_error) > 2.15:
            print("center error termination")
            done = True
            reward -= 250.0

        #reward -= 1.0 * abs(center_error)
        reward -= 3.0 * center_error**2

        reward -= 5.0 * yaw_rate**2


        if abs(yaw_rate) > 4.0:
            done = True
            print("circling termination")
            reward -= 200.0
        '''
        # =========================
        # 6. curvature
        # =========================
        curvature11 = self.curvature[
            (nearest_idx + 3) % n
        ]

        curvature12 = self.curvature[
            (nearest_idx + 8) % n
        ]

        curvature13 = self.curvature[
            (nearest_idx + 15) % n
        ]

        max_curvature = max(
            curvature11,
            curvature12,
            curvature13
        )

                
        target_speed = min(
            8.33,
            np.sqrt(
                5.5 /
                (max_curvature + 1e-4)
            )
        )
        #???
        reward -= 2.0 * max_curvature

        #理想のlookaheadを生成
        ideal_lookahead = np.clip(
            0.5
            + 0.28 * actual_speed
            - 3.5 * max_curvature,
            0.35,
            4.0
        )

        reward -= 1.0 * abs(
            lookahead - ideal_lookahead
        )
        
        reward -= 0.5 * abs(
            lookahead - self.prev_lookahead
        )

        # =========================
        # 7. speed reward
        # =========================
        v = actual_speed
        reward += 0.5 * v + 0.8 * (v / 8.33) ** 2 * 10
        
        if actual_speed < 0.05:
            self.stall_count += 1
        else:
            self.stall_count = 0


        if self.stall_count > 100:
            reward -= 100
            done = True

        # =========================
        # 8. steering penalty
        # =========================


        # =========================
        # 9. collision
        # =========================
        if collision:
            done = True
            print("collision!!")
            print(
                f"step: {self.step_count} | "
                f"reward: {reward:.2f} | "
                f"x: {x:.2f}, y: {y:.2f} | "
                f"speed: {actual_speed:.2f} | "
                #f"progress: {progress:.4f}"
            )
            reward -= 300.0
            

        reward = np.clip(
            reward,
            -20,
            50
        )

        # =========================
        # 10. state update
        # =========================

        self.prev_idx = nearest_idx
        self.prev_steering = steering
        self.prev_x = x
        self.prev_y = y
        self.prev_lookahead = lookahead
        self.step_count += 1
        self.prev_yaw = sim_obs['poses_theta'][0]
                # =========================
        # 11. termination
        # =========================
        #goal_idx = n - 1
        if self.step_count >= self.max_steps: # or nearest_idx >= goal_idx - 5:
            done = True

        # =========================
        # 12. logging
        # =========================
        if self.step_count % 500 == 0:
            print(
                f"step: {self.step_count} | "
                f"reward: {reward:.2f} | "
                f"x: {x:.2f}, y: {y:.2f} | "
                f"speed: {actual_speed:.2f} | "
                f"idx={nearest_idx} "
                f"lookahead: {lookahead} | "
                #f"progress: {progress:.4f}"
            )

        #if self.step_count % 100 == 0:
        #    print(
        #        f"idx={nearest_idx} "
        #        f"x={x:.2f} "
        #        f"y={y:.2f}"
        #    )

        # =========================
        # 13. observation
        # =========================
        obs_vector = np.array([
            actual_speed,
            curvature11,#近距離曲率
            curvature12,#中距離曲率
            curvature13,#遠距離曲率
            curvature12 - curvature11#曲率変化
        ], dtype=np.float32)

        if done:
            print(
                f"done | collision={collision} "
                #f"| center_error={center_error:.2f}"
            )

        info = {
            "collision": collision,
            "x": x,
            "y": y,
            "nearest_idx": nearest_idx,
            #"progress": progress
        }

        return obs_vector, reward, done, info

    def get_nearest_idx(self, x, y, prev, search_radius=30):
        n = len(self.waypoints)
        if prev is None:
            dists = np.linalg.norm(
                self.waypoints - np.array([x,y]),
                axis=1
            )
            return np.argmin(dists)
        

        # 最初のステップ、または前回のインデックスが未定義の場合は全探索
        if self.step_count == 0 or self.prev_idx is None:
            dists = np.linalg.norm(self.waypoints - np.array([x, y]), axis=1)
            return np.argmin(dists)

        #閉ループ化
        #-30 < i < 31, prev-30〜prev+30までの範囲でnearest_idx候補の番号を計算
        indices = [
            (prev + i) % n
            for i in range(-search_radius,
            
                        search_radius + 1)
        ]

        wp = self.waypoints[indices]

        #各候補と車両の位置を計算
        dists = np.linalg.norm(
            wp - np.array([x, y]),
            axis=1
        )
        #最小値をnearest_idxとして採用
        local_idx = np.argmin(dists)

        return indices[local_idx]
            
    def pure_pursuit(
        self,
        x,
        y,
        yaw,
        lookahead,
        actual_speed
    ):

        nearest = self.get_nearest_idx(
            x,
            y,
            self.prev_idx
        )

        n = len(self.waypoints)

        target_idx = nearest

        # -------------------------
        # Lookahead point search
        # -------------------------
        while True:

            dx = self.waypoints[target_idx, 0] - x
            dy = self.waypoints[target_idx, 1] - y

            if np.hypot(dx, dy) >= lookahead:
                break

            target_idx = (target_idx + 1) % n

        target_x = self.waypoints[target_idx, 0]
        target_y = self.waypoints[target_idx, 1]

        # -------------------------
        # vehicle frame transform
        # -------------------------
        dx = target_x - x
        dy = target_y - y

        x_local = (
            np.cos(yaw) * dx
            + np.sin(yaw) * dy
        )

        y_local = (
            -np.sin(yaw) * dx
            + np.cos(yaw) * dy
        )

        # -------------------------
        # Eq. (15)
        # gamma = 2y'/Ld²
        # -------------------------
        gamma = (
            2.0 * y_local
            / (lookahead**2 + 1e-6)
        )

        # -------------------------
        # Eq. (16)
        # low-pass filter
        # beta = 0.4
        # -------------------------
        beta = 0.4

        self.gamma_filtered = (
            (1.0 - beta)
            * self.gamma_filtered
            + beta * gamma
        )

        # -------------------------
        # Eq. (17)
        # -------------------------
        wheelbase = 2.14

        #速度依存にするか、gainはよく考える
        #speed_gain = 1.0

        v_min = 0.5
        v_max = 8.33

        g_max = 1.5
        g_min = 0.5

        m = (
            g_min - g_max
        ) / (
            v_max - v_min
        )
        

        b = g_max - m * v_min

        speed_gain = np.clip(
            m * actual_speed + b,
            g_min,
            g_max
        )
        

        steering = np.arctan(
            wheelbase
            * speed_gain
            * self.gamma_filtered
        )

        return steering