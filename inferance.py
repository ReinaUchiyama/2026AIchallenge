import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry  # 車両状態を取得するために追加
import numpy as np
from stable_baselines3 import SAC

class InferenceNode(Node):
    def __init__(self):
        super().__init__('inference_node')

        # 1. モデルのロード
        self.model = SAC.load(
            "best_model/best_model.zip",
            device="cpu"
        )

        # 2. パブリッシャーとサブスクライバーの設定
        self.pub = self.create_publisher(
            AckermannDriveStamped,
            '/drive',
            10
        )
        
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

        self.waypoints = raw_data[:,1:3] - map_origin

        self.x = 0.0
        self.y = 0.0
        
        
        # 実際の車両状態（速度やヨーレートなど）を反映するため、Odometryなどをサブスクライブ
        # ※使用しているシミュレータのトピック名に合わせて調整してください
        self.sub_odom = self.create_subscription(
            Odometry,
            '/ego_racecar/odom', 
            self.odom_callback,
            10
        )

        # 3. 制御タイマー (20Hz)
        self.timer = self.create_timer(0.05, self.run_inference)

        self.odom_received = False
        self.prev_idx = None

        # RacingEnvのresetに合わせた初期状態 (10次元)
        self.state = np.zeros(10, dtype=np.float32)
        self.prev_steering = 0.0

        self.prev_steering = 0.0
        self.prev_idx = 0

        self.prev_heading_error = 0.0
        self.prev_center_error = 0.0

        #print("wp0 =", self.waypoints[0])
        #print("wp1 =", self.waypoints[1])  
        
    
    def odom_callback(self, msg):
        self.odom_received = True
        #print("ODOM RECEIVED")
        """
        シミュレータからの入力を受け取り、RacingEnvと同じ8次元の観測ベクトル(obs_vector)を作成する
        """
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        self.x = x
        self.y = y
        
        # クォータニオンからyawを計算
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        vehicle_yaw = np.arctan2(siny_cosp, cosy_cosp)

        actual_speed = msg.twist.twist.linear.x
        yaw_rate = msg.twist.twist.angular.z

        # 一番近いウェイポイントの検索 (RacingEnvの get_nearest_idx 相当)
        n = len(self.waypoints)

        nearest_idx = self.get_nearest_idx(
            x,
            y,
            self.prev_idx
        )
        self.prev_idx = nearest_idx

        # 軌道の方向
        curr_pos = self.waypoints[nearest_idx]
        next_pos = self.waypoints[(nearest_idx + 1) % n]
        track_dir = next_pos - curr_pos
        track_dir = track_dir / (np.linalg.norm(track_dir) + 1e-6)

        # heading_error
        track_yaw = np.arctan2(track_dir[1], track_dir[0])
        
        heading_error = np.arctan2(np.sin(track_yaw - vehicle_yaw), np.cos(track_yaw - vehicle_yaw))

        # center_error
        relative = np.array([x - curr_pos[0], y - curr_pos[1]])
        center_error = track_dir[0] * relative[1] - track_dir[1] * relative[0]

        # error rate
        heading_error_rate = (
            heading_error - self.prev_heading_error
        )

        center_error_rate = (
            center_error - self.prev_center_error
        )

        # 保存
        self.prev_heading_error = heading_error
        self.prev_center_error = center_error

        # 曲率の計算
        curvature1 = self.calc_curvature(nearest_idx, 5)
        curvature2 = self.calc_curvature(nearest_idx, 10)
        curvature3 = self.calc_curvature(nearest_idx, 15)

        self.prev_heading_error = heading_error
        self.prev_center_error = center_error

        # 8次元の観測空間を更新
        self.state = np.array([
            center_error,
            heading_error,
            center_error_rate,
            heading_error_rate,
            actual_speed,
            self.prev_steering,
            curvature1,
            curvature2,
            curvature3,
            yaw_rate
        ], dtype=np.float32)

        #print(
        #    f"x={x:.3f} "
        #    f"y={y:.3f} "
        #    f"idx={nearest_idx} "
        #    f"center={center_error:.3f} "
        #    f"heading={heading_error:.3f}"
        #)
        

    def calc_curvature(self, idx, lookahead):
        n = len(self.waypoints)
        p_prev = self.waypoints[(idx + lookahead - 1) % n]
        p_curr = self.waypoints[(idx + lookahead) % n]
        p_next = self.waypoints[(idx + lookahead + 1) % n]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        return np.clip(1.0 - cos_angle, 0.0, 1.0)

    def run_inference(self):

        print("vehicle")
        print(self.x, self.y)

        print("waypoint0")
        print(self.waypoints[0])

        print("distance")
        print(
            np.linalg.norm(
                np.array([self.x, self.y])
                - self.waypoints[0]
            )
        )

        if not self.odom_received:
            return
        
        obs = self.state

        # モデルからアクション（-1.0 〜 1.0 の範囲）を推論
        action, _ = self.model.predict(obs, deterministic=True)

        # RacingEnv.step() 内の変換式を完全に再現する
        # 1. ステアリングの変換
        steering = np.clip(action[0], -1.0, 1.0)
        steer_cmd = 0.4 * steering

        # 2. 速度の変換
        # Env側: 0.5 + (action[1] + 1) * 0.5 * (3.0 - 0.5)
        speed_cmd = 0.5 + (action[1] + 1) * 0.5 * (8.333 - 0.5)

        # 次のステップのために現在のステアリングを保存
        self.prev_steering = steer_cmd

        # ROS 2 メッセージの作成と送信
        cmd = AckermannDriveStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.drive.steering_angle = steer_cmd
        cmd.drive.speed = speed_cmd

        self.pub.publish(cmd)
        
        self.get_logger().info(
            f"Speed: {speed_cmd:.2f}, "
            f"Steer: {steer_cmd:.2f}, "
            f"Center Error: {obs[0]:.2f}, "
            f"x: {self.x:.3f}, "
            f"y: {self.y:.3f}"
        )
    def get_nearest_idx(self, x, y, prev, search_radius=30):
        n = len(self.waypoints)
        indices = [
            (prev + i) % n
            for i in range(-search_radius, search_radius + 1)
        ]
        wp = self.waypoints[indices]
        dists = np.linalg.norm(
            wp - np.array([x, y]),
            axis=1
        )

        local_idx = np.argmin(dists)

        return indices[local_idx]

def main():
    rclpy.init()
    node = InferenceNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()



if __name__ == '__main__':
    main()