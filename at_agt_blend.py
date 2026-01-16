import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
import torch 
import torch.nn as nn
from collections import deque
import numpy as np
from geometry_msgs.msg import Pose, Twist, Quaternion
from geometry_msgs.msg import PoseWithCovarianceStamped
from tf2_ros import Buffer, TransformListener
import math
import time
import csv
from actor import LidarAutoencoder
from actor import SliceLidar
from wall_follower_node import WallFollowerExpert
from nav_msgs.msg import Odometry
from collections import deque

from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from builtin_interfaces.msg import Duration
from nav_msgs.msg import Odometry

from tf_transformations import euler_from_quaternion 
from at_agt_train import LidarCorrectionModel  

reset=False  

class PIDController:
    """Generic PID controller for scalar errors (works for yaw, speed, etc.)"""
    def __init__(self, K_P=1.0, K_I=0.0, K_D=0.0, dt=0.03):
        self._k_p = K_P
        self._k_i = K_I
        self._k_d = K_D
        self._dt = dt
        self._error_buffer = deque(maxlen=40)

    def compute(self, target, current):
        error = target - current
        self._error_buffer.append(error)

        if len(self._error_buffer) >= 2:
            de = (self._error_buffer[-1] - self._error_buffer[-2]) / self._dt
            ie = sum(self._error_buffer) * self._dt
        else:
            de, ie = 0.0, 0.0

        control = (self._k_p * error) + (self._k_d * de) + (self._k_i * ie)
        return np.clip(control, -1.0, 1.0)

class StateWallFollower:
    """Wall following logic without ROS node overhead"""
    def __init__(self):
        self.left = "O"
        self.front = "F"
        self.wall = "S"
        self.state = "forward"
        self.current_facing = 0
        self.left_min_dist = 0.4
        self.forward_min_dist = 20.0
        
        # Wall-following parameters
        self.target_distance = 1.0
        self.max_speed = 1.5
        self.min_speed = 0.8
        self.kp_steering = 0.8
        self.kp_speed = 0.5
        
        # FSM setup
        self.state_transition_matrix = np.array([
            [[1], [2]],
            [[0], [2]]
        ])
        self.state_encoding = {'forward': 0, 'left': 1, 'right': 2}
        self.state_decoding = {0: 'forward', 1: 'left', 2: 'right'}
        self.condition_encoding = {'F': 0, 'O': 1}

    def process_lidar(self, ranges, angle_min, angle_increment):
        """Process lidar data and update internal state"""
        front_window = []
        left_window = []

        for i in range(len(ranges)):
            angle = angle_min + i * angle_increment

            if -0.1 < angle < 0.1 and ranges[i]:
                front_window.append(ranges[i])

            if 1.47 < angle < 1.67 and ranges[i]:
                left_window.append(ranges[i])

        self.forward_min_dist = np.median(front_window) if front_window else 999.0
        self.left_min_dist = np.median(left_window) if left_window else 999.0

        self.left = "O" if self.left_min_dist < 0.8 else "F"
        self.front = "O" if self.forward_min_dist < 1.0 else "F"
        self.wall = "C" if self.left_min_dist < 0.8 else "S"

        if self.front == "O" and self.left == "O":
            self.current_facing = "corner"
        elif self.front == "O":
            self.current_facing = "front_blocked"
        elif self.left == "O":
            self.current_facing = "left_blocked"
        else:
            self.current_facing = "clear"

    def update_state(self):
        """Update FSM state"""
        left_cond_encoding = self.condition_encoding[self.left]
        front_cond_encoding = self.condition_encoding[self.front]
        new_state_encoded = self.state_transition_matrix[left_cond_encoding, front_cond_encoding][0]
        self.state = self.state_decoding[new_state_encoded]

    def compute_control(self):
        """Compute steering and speed using wall-following logic"""
        error = self.left_min_dist - self.target_distance
        steering_angle = self.kp_steering * error
        
        max_steering = 0.4
        steering_angle = np.clip(steering_angle, -max_steering, max_steering)
        
        speed_reduction = abs(steering_angle) * self.kp_speed
        speed = self.max_speed - (self.max_speed - self.min_speed) * speed_reduction / max_steering
        
        if self.forward_min_dist < 1.5:
            speed = self.min_speed * 0.5
            steering_angle = -0.4
        
        return steering_angle, speed    

class AG_AGT_Blend(Node):
    def __init__(self):
        super().__init__('AG_AGT_Blend')

        #this one input: 64D lidar, output dx dy
        model_path="/sim_ws/src/ground_truth/raw_data/optimized_trace_lookahead_2/dagger_spielberg_100m_0e_full_lap.pth"
        
        # model_path="/sim_ws/src/ground_truth/raw_data/optimized_trace_with_speed/spielberg_150m_50e_speed_lidar_history.pth"

        self.model_duration = 200
        self.expert_duration = 0
        self.lookahead = 2
        self.expert_path = np.loadtxt(
            "/sim_ws/src/ground_truth/raw_data/optimized_trace_lookahead_3/farthest_point_perfect_trace.csv",
            delimiter=","
        )
        self.expert = StateWallFollower()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.steering_history = deque(maxlen=12)

        #self.lidar_history = deque(maxlen=self.history_length)        

        self.model = LidarCorrectionModel(input_dim=64, output_dim=2)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        self.counter = 0

        print(f"Using device: {self.device}")

        scalers = np.load("/sim_ws/src/ground_truth/raw_data/scalers_64D.npz")
        self.scaler_X_mean = scalers["X_mean"]
        self.scaler_X_std = scalers["X_std"]
        self.scaler_y_mean = scalers["y_mean"]
        self.scaler_y_std = scalers["y_std"]

        # Initial car state
        self.start_position = [0.0, 0.0]
        self.yaw = 0.0
        self.x = 0
        self.y = 0
        self.speed_current = 0.0

        self.min_distance = 0.1
        self.max_distance = 20.0
        self.max_steering = 0.4
        self.speed = 1.0
        self.angle_window = math.radians(30.0)
        self.front_weight = 2.0
        self.reactive_distance = 1.5

        self.lateral_pid = PIDController(K_P=0.4, K_I=0.0, K_D=0.05, dt=0.03)
        self.longitudinal_pid = PIDController(K_P=0.4, K_I=0.0, K_D=0.05, dt=0.03)

        # Autoencoder setup
        self.autoencoder = LidarAutoencoder(input_dim=1080, encoding_dim=64)
        self.autoencoder.to(self.device)
        autoencoder_path = "auto_encoder_data/lidar_autoencoder_64D.pth"
        checkpoint_ae = torch.load(autoencoder_path, map_location=self.device)
        encoder_state_dict = {k.replace('encoder.', ''): v for k, v in checkpoint_ae['model_state_dict'].items() if k.startswith('encoder.')}
        self.autoencoder.encoder.load_state_dict(encoder_state_dict)
        self.autoencoder.eval()

        # ROS publishers and subscribers
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_callback, 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.reset_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)

        # Fix-vector visualization publishers
        self.fix_vec_pub_expert = self.create_publisher(Marker, '/fix_vec_expert', 10)
        self.fix_vec_pub_model = self.create_publisher(Marker, '/fix_vec_model', 10)
        self.fix_vec_pub_expected = self.create_publisher(Marker, '/fix_vec_expected', 10)
        self.target_point_pub = self.create_publisher(Marker, '/target_point', 10)

        self.csv_file = open(
            #speed_lidar_history
            f"/sim_ws/src/ground_truth/raw_data/optimized_trace_with_speed/spielberg_{self.model_duration}m_{self.expert_duration}e_speed_lidar_history.csv",
            "a",
            newline=""
        )
        self.csv_writer = csv.writer(self.csv_file)

        self.get_logger().info("Waypoint inference node started and model loaded successfully.")

    def draw_fix_vector_model(self, car_pos, vec):
        self.draw_fix_vector(
            pub=self.fix_vec_pub_model,
            color=(0.0, 0.0, 1.0),
            car_pos=car_pos,
            vec=vec
        )
    
    def draw_fix_vector_expert(self, car_pos, vec):
        self.draw_fix_vector(
            pub=self.fix_vec_pub_expert,
            color=(1.0, 0.0, 0.0),
            car_pos=car_pos,
            vec=vec
        )
    
    def draw_fix_vector_expected(self, car_pos, vec):
        self.draw_fix_vector(
            pub=self.fix_vec_pub_expected,
            color=(0.0, 1.0, 0.0),
            car_pos=car_pos,
            vec=vec
        )
    
    def draw_target_point(self, target_point):
        """Draw the target waypoint as a green sphere in RViz"""
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "target_waypoint"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        
        marker.pose.position.x = float(target_point[0])
        marker.pose.position.y = float(target_point[1])
        marker.pose.position.z = 0.2
        
        marker.pose.orientation.w = 1.0
        
        marker.scale.x = 0.4
        marker.scale.y = 0.4
        marker.scale.z = 0.4
        
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0
        
        marker.lifetime.sec = 0
        marker.lifetime.nanosec = 0
        
        self.target_point_pub.publish(marker)
    
    def find_farthest_point(self, scan_msg):
        """Find the farthest point in the scan with smoothing and front preference"""
        ranges = np.nan_to_num(np.array(scan_msg.ranges), nan=0.0, posinf=0.0, neginf=0.0)
        filtered_ranges = np.copy(ranges)
        filtered_ranges[(ranges < self.min_distance) | (ranges > self.max_distance)] = 0.0

        if np.max(filtered_ranges) == 0.0:
            return None, 0.0

        angles = np.linspace(scan_msg.angle_min, scan_msg.angle_max, len(scan_msg.ranges))
        front_factor = 1.0 + self.front_weight * np.cos(angles)**2
        weighted_ranges = filtered_ranges * front_factor

        smoothed_ranges = np.zeros_like(weighted_ranges)
        num_points = len(weighted_ranges)
        half_window = int(self.angle_window / scan_msg.angle_increment / 2)

        for i in range(num_points):
            window_indices = [(i + j) % num_points for j in range(-half_window, half_window + 1)]
            window_ranges = weighted_ranges[window_indices]
            valid_ranges = window_ranges[window_ranges > 0]
            if len(valid_ranges) > 0:
                central_half_window = half_window // 2
                central_indices = [(i + j) % num_points for j in range(-central_half_window, central_half_window + 1)]
                central_ranges = weighted_ranges[central_indices]
                central_valid = central_ranges[central_ranges > 0]
                if len(central_valid) > 0:
                    smoothed_ranges[i] = 0.7 * np.min(central_valid) + 0.3 * np.min(valid_ranges)
                else:
                    smoothed_ranges[i] = np.mean(valid_ranges)
            else:
                smoothed_ranges[i] = 0

        max_idx = np.argmax(smoothed_ranges)
        return angles[max_idx], ranges[max_idx]
    
    def calculate_steering_angle(self, target_angle, distance):
        dampening_factor = 0.6
        base_steering = target_angle * dampening_factor
        reactivity = max(0, 1.0 - (distance / self.reactive_distance))
        reactive_steering = base_steering * (1.0 + 0.7 * reactivity)
        if abs(reactive_steering) > 0.1:
            turn_direction = 1.0 if reactive_steering > 0 else -1.0
            reactive_steering = turn_direction * max(0.12, abs(reactive_steering))
        return reactive_steering
    
    def draw_fix_vector(self, pub, color, car_pos, vec):
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.scale.x = 0.1
        marker.scale.y = 0.2
        marker.scale.z = 0.2
        marker.color.r, marker.color.g, marker.color.b = color
        marker.color.a = 1.0

        p0 = Point()
        p0.x = float(car_pos[0])
        p0.y = float(car_pos[1])
        p1 = Point()
        p1.x = car_pos[0] + vec[0]
        p1.y = car_pos[1] + vec[1]

        marker.points = [p0, p1]
        pub.publish(marker)
    
    def get_expert_action(self, scan_msg):
        """Return (steering, speed) given a LaserScan"""
        if len(scan_msg.ranges) == 0:
            return 0.0, 0.0

        target_angle, max_distance = self.find_farthest_point(scan_msg)
        if target_angle is None:
            return 0.0, 0.0

        steering = self.calculate_steering_angle(target_angle, max_distance)
        steering = max(-self.max_steering, min(self.max_steering, steering))
        speed = self.adaptive_speed(steering, max_distance)
        return steering, speed
    
    def adaptive_speed(self, steering_angle, distance):
        steering_factor = 1.0 - (abs(steering_angle) / self.max_steering) * 0.9
        distance_factor = min(1.0, distance / (self.reactive_distance * 2.5))
        max_corner_speed_factor = 0.8
        return self.speed * max(0.4, min(max_corner_speed_factor, steering_factor * distance_factor))
    
    def odom_callback(self, msg: Odometry):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        quaternion = (q.x, q.y, q.z, q.w)
        _, _, yaw = euler_from_quaternion(quaternion)
        self.yaw = yaw

        linear_vel = msg.twist.twist.linear
        self.speed_current = math.sqrt(linear_vel.x**2 + linear_vel.y**2)
    
    def reset_car_position(self):
        pose_msg = PoseWithCovarianceStamped()
        pose_msg.header.frame_id = 'map'
        pose_msg.header.stamp.sec = int(time.time())
        
        pose_msg.pose.pose.position.x = self.start_position[0]
        pose_msg.pose.pose.position.y = self.start_position[1]
        pose_msg.pose.pose.position.z = 0.0
        
        self.reset_pub.publish(pose_msg)
        time.sleep(0.5)
        
        return True
    
    def get_target_point(self, car_x, car_y, car_yaw):
        car_pos = np.array([car_x, car_y])
        
        dists = np.linalg.norm(self.expert_path - car_pos, axis=1)
        closest_idx = np.argmin(dists)
        
        num_points = len(self.expert_path)
        for offset in range(num_points):
            idx = (closest_idx + offset) % num_points
            dist_from_car = dists[idx]
            
            if dist_from_car >= self.lookahead:
                return self.expert_path[idx]
        
        return None
    
    def scan_callback(self, scan_msg):
        # Safety check: reset if too close to wall
        min_distance = min(scan_msg.ranges)
        if min_distance < 0.1:
            self.reset_car_position()
            return
        
        # Preprocess lidar data
        ranges = np.array(scan_msg.ranges, dtype=np.float32)
        ranges = np.nan_to_num(ranges, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Encode lidar to 64D
        with torch.no_grad():
            lidar_tensor = torch.from_numpy(ranges).float().to(self.device)
            encoded = self.autoencoder.encoder(lidar_tensor.unsqueeze(0))
            encoded_np = encoded.cpu().numpy().flatten()  # <-- ADD .flatten() HERE
        
        #self.lidar_history.append(encoded_np)

        #if len(self.lidar_history) < self.history_length:
            #return  # Don't write to CSV yet

        #_history = np.concatenate(list(self.lidar_history))
        X_scaled = (encoded_np - self.scaler_X_mean) / self.scaler_X_std
        X_tensor = torch.from_numpy(X_scaled).float().unsqueeze(0).to(self.device)
                
        # Get target point and expected direction
        target_point = self.get_target_point(self.x, self.y, self.yaw)
        if target_point is None:
            self.get_logger().warn("No target point found!")
            return
        
        fix_vec_world = target_point - np.array([self.x, self.y])
        car_pos = np.array([self.x, self.y])
        
        # Convert expected vector to car frame
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        R_inv = np.array([[c, s], [-s, c]])
        fix_vec_car = R_inv @ fix_vec_world
        
        steering_angle = 0.0
        
        # --- MODEL PHASE ---
        if self.counter < self.model_duration:

            if self.counter == 0:
                self.get_logger().info(f"MODEL phase active for {self.model_duration} steps")

            
            
            self.model.eval()
            with torch.no_grad():
                y_pred_scaled = self.model(X_tensor).cpu().numpy()
                y_pred = y_pred_scaled * self.scaler_y_std + self.scaler_y_mean
            
            pred_dx, pred_dy = y_pred[0] #include ,speed whenw orking with 3 values

            model_vec_car = np.array([pred_dx, pred_dy])
            
            # ============ DEBUGGING ============
            if self.counter % 10 == 0 or pred_dx < 0:
                print(f"\n{'='*60}")
                print(f"Step {self.counter} | Car: ({self.x:.2f}, {self.y:.2f}) @ {np.degrees(self.yaw):.1f}°")
                print(f"{'='*60}")
                print(f"Expected (car): [{fix_vec_car[0]:6.3f}, {fix_vec_car[1]:6.3f}]")
                print(f"Model (car):    [{model_vec_car[0]:6.3f}, {model_vec_car[1]:6.3f}]")
                print(f"Magnitude:      Expected={np.linalg.norm(fix_vec_car):.3f}m, Model={np.linalg.norm(model_vec_car):.3f}m")
                
                expected_angle = np.degrees(np.arctan2(fix_vec_car[1], fix_vec_car[0]))
                model_angle = np.degrees(np.arctan2(model_vec_car[1], model_vec_car[0]))
                angle_error = model_angle - expected_angle
                
                while angle_error > 180:
                    angle_error -= 360
                while angle_error < -180:
                    angle_error += 360
                
                print(f"Expected angle: {expected_angle:7.2f}°")
                print(f"Model angle:    {model_angle:7.2f}°")
                print(f"Error:          {angle_error:7.2f}°")
                
                if pred_dx < 0:
                    print(f"⚠ BACKWARD PREDICTION! dx={pred_dx:.3f}")
                if abs(angle_error) > 90:
                    print(f"⚠ LARGE ERROR! Vector flip detected!")
                if abs(angle_error) > 30:
                    print(f"⚠ Significant angle error")
                
                print(f"{'='*60}\n")
            # ===================================
            
            # Compute steering from car-frame prediction
            desired_yaw_local = math.atan2(model_vec_car[1], model_vec_car[0])
            steering_angle = -self.lateral_pid.compute(0.0, desired_yaw_local)

            self.steering_history.append(steering_angle)
            avg_steering = np.median(self.steering_history)
            steering_angle = avg_steering
            
            self.csv_writer.writerow(
                 [ fix_vec_car[0], fix_vec_car[1],self.speed_current]
            )            
            # Convert to world frame for visualization
            R = np.array([[np.cos(self.yaw), -np.sin(self.yaw)],
                        [np.sin(self.yaw), np.cos(self.yaw)]])
            model_vec_world = R @ model_vec_car
            
            # normalize so vectors look nicer
            viz_scale = 2.0
            fix_vec_world_norm = fix_vec_world / (np.linalg.norm(fix_vec_world) + 1e-8)
            model_vec_world_norm = model_vec_world / (np.linalg.norm(model_vec_world) + 1e-8)
            
            self.draw_fix_vector_expected(car_pos, fix_vec_world_norm * viz_scale)
            self.draw_fix_vector_model(car_pos, model_vec_world_norm * viz_scale)
            self.draw_target_point(target_point)
        
        # --- EXPERT PHASE ---
        else:
            if self.counter == self.model_duration:
                self.get_logger().info(f"⚙ EXPERT phase active for {self.expert_duration} steps")
            
            steering_angle, speed = self.get_expert_action(scan_msg)
                        
            self.csv_writer.writerow(
                 [fix_vec_car[0], fix_vec_car[1],self.speed_current]
            )                    
            # Visualize
            viz_scale = 3.0
            fix_vec_world_norm = fix_vec_world / (np.linalg.norm(fix_vec_world) + 1e-8)
            self.draw_fix_vector_expert(car_pos, fix_vec_world_norm * viz_scale)
            self.draw_target_point(target_point)
            
            if self.counter % 100 == 0:
                print(f"[Expert {self.counter}] Collecting data... Car @ ({self.x:.2f}, {self.y:.2f})")
        
        # Cycle management
        if self.counter >= self.model_duration + self.expert_duration:
            self.counter = 0
            self.get_logger().info("🔄 Cycle complete - restarting MODEL phase")
        
        self.counter += 1
        
        # Publish drive command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(np.clip(steering_angle, -self.max_steering, self.max_steering))
        drive_msg.drive.speed = float(self.speed)
        self.drive_pub.publish(drive_msg)


def main(args=None):
    rclpy.init(args=args)
    node = AG_AGT_Blend()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()