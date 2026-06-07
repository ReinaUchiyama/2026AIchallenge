import gym
from gym import spaces
import numpy as np
import matplotlib.pyplot as plt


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

        # csvのx,y座標
        waypoints = raw_data[:, 1:3]

        # UTM → ローカル座標
        waypoints = waypoints - map_origin

        # 必要ならY反転
        # waypoints[:, 1] *= -1

        self.waypoints = waypoints.astype(np.float32)

        #print(
        #    f"Waypoint range:"
        #    f" x[{self.waypoints[:,0].min():.2f}, {self.waypoints[:,0].max():.2f}]"
        #    f" y[{self.waypoints[:,1].min():.2f}, {self.waypoints[:,1].max():.2f}]"
        #)
        

        # =========================
        # environment
        # =========================
        self.max_steps = 10000

        self.env = gym.make(
            "f110_gym:f110-v0",
            map="maps/occupancy_grid_map",
            map_ext=".pgm",
            num_agents=1
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(10,),
            dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([ 1.0,  1.0], dtype=np.float32),
            dtype=np.float32
        )
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        self.step_count = 0
        self.prev_x, self.prev_y = None, None
        self.prev_steering = 0.0

        # 進捗系の初期化
        self.prev_progress = 0.0
        self.prev_progress_old = 0.0
        self.prev_progress_dist = 0.0

        self.prev_center_error = 0.0
        self.prev_heading_error = 0.0

        # 初期姿勢（waypointの進行方向）
        dx = self.waypoints[1, 0] - self.waypoints[0, 0]
        dy = self.waypoints[1, 1] - self.waypoints[0, 1]
        start_yaw = np.arctan2(dy, dx)
        #print(start_yaw)

        start_x = self.waypoints[0, 0]
        start_y = self.waypoints[0, 1]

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
            0.0,  # center_error
            0.0,  # heading_error
            0.0,  # speed
            0.0,  # steering
            0.0,  # curvature
            0.0,
            0.0,
            0.0,
            0.0,
            0.0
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

        # =========================
        # 1. action処理
        # =========================
        steering = np.clip(action[0], -1.0, 1.0)
        steering = 0.4 * steering

        command_speed = np.clip(action[1], -1.0, 1.0)
        command_speed = 0.5 + (command_speed + 1) * 0.5 * (8.333 - 0.5)

        action_array = np.array([[steering, command_speed]])

        # =========================
        # 2. simulator step
        # =========================
        sim_obs, sim_reward, sim_done, sim_info = self.env.step(action_array)
    

        actual_speed = sim_obs['linear_vels_x'][0]
        collision = sim_obs['collisions'][0]
        x = sim_obs['poses_x'][0]
        y = sim_obs['poses_y'][0]
        yaw_rate = sim_obs['ang_vels_z'][0]

        done = done or sim_done

        # =========================
        # 3. waypoint tracking
        # =========================
        nearest_idx = self.get_nearest_idx(x, y, self.prev_idx)
        n = len(self.waypoints)

        curr_wp = self.waypoints[nearest_idx]
        prev_wp = self.waypoints[self.prev_idx]

        step_dist = np.linalg.norm(curr_wp - prev_wp)

        # 後退っぽい挙動を抑制（任意だが重要）
        direction_check = np.dot(
            curr_wp - prev_wp,
            np.array([x - prev_wp[0], y - prev_wp[1]])
        )

        if direction_check < 0:
            step_dist *= -1.0  # 後退扱い

        self.prev_progress_dist += step_dist
        progress = self.prev_progress_dist

        reward += 2.0 * step_dist

        # =========================
        # 4. track geometry
        # =========================
        curr_pos = self.waypoints[nearest_idx]
        next_pos = self.waypoints[(nearest_idx + 1) % n]

        track_dir = next_pos - curr_pos
        track_dir = track_dir / (np.linalg.norm(track_dir) + 1e-6)

        track_yaw = np.arctan2(track_dir[1], track_dir[0])
        vehicle_yaw = sim_obs['poses_theta'][0]

        heading_error = track_yaw - vehicle_yaw
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
        reward -= 6.0 * abs(heading_error)
        #reward += 3.0 * np.cos(heading_error)

        # =========================
        # 5. cross track error
        # =========================
        relative = np.array([x - curr_pos[0], y - curr_pos[1]])
        cross = track_dir[0] * relative[1] - track_dir[1] * relative[0]
        center_error = cross

        heading_error_rate = heading_error - self.prev_heading_error
        center_error_rate = center_error - self.prev_center_error
        reward -= 5.0 * abs(center_error_rate)
        reward -= 8.0 * abs(heading_error_rate)



        if abs(center_error) > 2.15:
            print("center error termination")
            done = True
            reward -= 250.0

        #reward -= 1.0 * abs(center_error)
        reward -= 3.0 * center_error**2

        reward -= 5.0 * yaw_rate**2

        if abs(heading_error) > np.pi/2:
            done = True
            print("heading_error termination")
            reward -= 200.0

        if abs(yaw_rate) > 4.0:
            done = True
            print("circling termination")
            reward -= 200.0

        # =========================
        # 6. curvature
        # =========================
        curvature11 = np.clip(self.calc_curvature(nearest_idx, 5), 0.0, 1.0)
        curvature12 = np.clip(self.calc_curvature(nearest_idx, 10), 0.0, 1.0)
        curvature13 = np.clip(self.calc_curvature(nearest_idx, 15), 0.0, 1.0)

        # =========================
        # 7. speed reward
        # =========================
        reward += 1.2 * actual_speed

        # =========================
        # 8. steering penalty
        # =========================
        steer_change = steering - self.prev_steering
        smooth_weight = np.exp(-10.0 * curvature13)

        reward -= 5.0 * smooth_weight * abs(steer_change)
        reward -= 0.1 * (steering ** 2)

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
                f"progress: {progress:.4f}"
            )
            reward -= 300.0
            

        # =========================
        # 10. state update
        # =========================
        self.prev_idx = nearest_idx
        self.prev_steering = steering
        self.prev_x = x
        self.prev_y = y
        self.step_count += 1
        self.prev_center_error = center_error
        self.prev_heading_error = heading_error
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
                f"progress: {progress:.4f}"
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
            center_error,
            heading_error,
            center_error_rate,
            heading_error_rate,
            actual_speed,
            steering,
            curvature11,
            curvature12 ,
            curvature13 ,
            yaw_rate
         ], dtype=np.float32)

        if done:
            print(
                f"done | collision={collision} "
                f"| center_error={center_error:.2f}"
            )

        info = {
            "collision": collision,
            "x": x,
            "y": y,
            "nearest_idx": nearest_idx,
            "progress": progress
        }

        return obs_vector, reward, done, info

    def calc_curvature(self, idx, lookahead):
        n = len(self.waypoints)

        p_prev = self.waypoints[(idx + lookahead - 1) % n]
        p_curr = self.waypoints[(idx + lookahead) % n]
        p_next = self.waypoints[(idx + lookahead + 1) % n]

        v1 = p_curr - p_prev
        v2 = p_next - p_curr

        cos_angle = np.dot(v1, v2) / (
            np.linalg.norm(v1) *
            np.linalg.norm(v2) + 1e-6
        )

        return 1.0 - cos_angle 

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