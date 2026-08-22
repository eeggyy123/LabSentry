"""
节点之间移动关系用 U/D/L/R ，表示静态地图上的绝对朝向。
小车当前朝向用 N/S/E/W 来描述，表示静态地图上的绝对朝向。
"""


import asyncio
import json
import time
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Lock
from typing import List, Optional, Tuple

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

# 静态拓扑地图：0 表示可通行，2 表示墙/不可通行。
# 这里仍然保留原来的离散地图，让上层 controller 继续按网格规划。
BASE_MAP = [
    [2, 2, 2, 0, 2, 2, 2],
    [2, 2, 0, 0, 0, 2, 2],
    [2, 2, 0, 2, 0, 2, 2],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 2, 0, 2, 0, 2, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 2, 0, 2, 0, 2, 0],
    [0, 0, 0, 0, 0, 0, 0],
]

ROWS = 8
COLS = 7
START_POS = (0, 3)

# 上层 controller 仍然使用离散方向指令。
# robot 节点的职责不是重新规划，而是把“向某方向移动一步”
# 转换成连续世界中的循迹、停障、到达路口判定。
DIRECTIONS: List[Tuple[str, int, int]] = [
    ("U", -1, 0),
    ("D", 1, 0),
    ("L", 0, -1),
    ("R", 0, 1),
]

DIR_TO_DELTA = {name: (dr, dc) for name, dr, dc in DIRECTIONS}
Cell = Tuple[int, int]

# ──────────────────────────────────────────────
# 方向(move_dir) 与 车体朝向(heading) 的映射
# ──────────────────────────────────────────────
# move_dir 是“地图绝对方向”(U/D/L/R)，由上层 controller 按网格行列差算出；
# heading 是“车体当前对着的罗盘朝向”(N/S/E/W)。
# 两者不一定一致：到达路口后，需要先把车体转到 move_dir 对应的朝向，才能继续直行。

# 基于 DIRECTIONS 的约定：U=(-1,0)向上=北, D=(1,0)向下=南, L=(0,-1)向左=西, R=(0,1)向右=东。
DIR_TO_HEADING = {"U": "N", "D": "S", "L": "W", "R": "E"}

# 罗盘朝向按“顺时针”排列，相邻两项相差 90°。
# 用下标做模 4 运算即可表达旋转：+1=顺时针(右转)，-1=逆时针(左转)，+2=掉头。
HEADING_ORDER = ["N", "E", "S", "W"]

# 朝向差(顺时针格数) -> 车体相对转向指令。
# 0:无需转向直行  1:右转90°  2:掉头180°  3:左转90°
_DIFF_TO_TURN = {0: "F", 1: "R", 2: "B", 3: "L"}

# 相对转向指令 -> 在 HEADING_ORDER 上的顺时针步进量。
_TURN_STEP = {"L": -1, "R": 1, "B": 2}

# UPDATE: 增加转向
def relative_turn(heading: str, move_dir: str) -> str:
    """
    根据当前车体朝向和目标绝对方向，算出车体需要执行的相对转向。

    Args:
        heading: 当前车体朝向，"N"/"S"/"E"/"W"
        move_dir: 目标绝对方向，"U"/"D"/"L"/"R"

    Returns:
        相对转向指令："F" 直行(无需转向), "R" 右转, "B" 掉头, "L" 左转
    """
    target_heading = DIR_TO_HEADING[move_dir]
    diff = (HEADING_ORDER.index(target_heading) - HEADING_ORDER.index(heading)) % 4
    return _DIFF_TO_TURN[diff]


def heading_after_turn(heading: str, turn_dir: str) -> str:
    """
    在车体执行一次相对转向后，返回更新后的罗盘朝向。

    Args:
        heading: 转向前的朝向，"N"/"S"/"E"/"W"
        turn_dir: 相对转向指令，"L"/"R"/"B"

    Returns:
        转向后的朝向，"N"/"S"/"E"/"W"
    """
    step = _TURN_STEP[turn_dir]
    return HEADING_ORDER[(HEADING_ORDER.index(heading) + step) % 4]


# 感知节点与控制节点之间的约定 topic。
# perception_result: 下游功能包发布的感知结果（JSON 字符串）
# cmd_vel: robot 根据感知结果输出给底盘的速度命令
PERCEPTION_TOPIC = "perception_result"
CMD_VEL_TOPIC = "cmd_vel"

# 局部控制循环频率。robot.move() 在收到一次 move 指令后，
# 会以该频率不断读取最新感知结果并输出控制。
CONTROL_HZ = 15.0

# 感知消息的最大可接受延迟。
# 如果超过这个时间还没拿到新的 perception_result，
# 默认认为感知已经失效，此时 robot 应先停车等待，而不是盲目继续前进。
PERCEPTION_TIMEOUT_SEC = 0.5

# 最短跟踪时间。
# 用来避免“刚起步就因为单帧误判 junction 而立刻返回 moved”。
MIN_TRACKING_TIME_SEC = 0.8

# 连续多少帧识别为 junction，才认为真的到达了路口节点。
# 这是一个简单但实用的时间滤波，能抑制单帧抖动。
JUNCTION_CONFIRM_FRAMES = 4

# 角速度饱和上限，避免误差较大时转向过猛。
MAX_ANGULAR_Z = 1.2

# 简单 P 控制增益：angular_z = ANGLE_GAIN * angle_error。
# 这里假设下游感知节点给出的 angle_error 已经是“车体应该向左/右修正多少”的量。
ANGLE_GAIN = 1.8

# 不同路径类型下的默认前进速度。
# 路口更慢，unknown 更保守，straight 可以快一点。
LINEAR_SPEED_STRAIGHT = 0.16
LINEAR_SPEED_JUNCTION = 0.08
LINEAR_SPEED_UNKNOWN = 0.06


def log(msg: str) -> None:
    """统一日志输出，避免 print 缓冲导致终端里看起来没反应。"""
    print(msg, flush=True)



def apply_dir(src: Cell, dir_name: str) -> Cell:
    """将离散方向指令作用到当前网格坐标，得到目标格。"""
    dr, dc = DIR_TO_DELTA[dir_name]
    return (src[0] + dr, src[1] + dc)


@dataclass
class PerceptionSample:
    """
    保存最近一次感知结果。

    当前只保留两个核心字段：
    1. angle_error: 偏差角 / 转向误差
    2. path_type: 路径类型，约定至少包含 straight / junction / blocked

    stamp 记录消息进入 robot 节点的本地时间，
    用于判断消息是否已经过期。
    """

    angle_error: float
    path_type: str
    stamp: float

    @property
    def is_stale(self) -> bool:
        """感知消息是否已经超时。"""
        return (time.time() - self.stamp) > PERCEPTION_TIMEOUT_SEC


class PerceptionBuffer:
    """
    线程安全的“最新感知结果缓存”。

    ROS 回调在线程池里执行，robot.move() 在另一个执行路径里轮询读取，
    所以这里用一个很轻量的 Lock 保护 latest sample，避免并发读写问题。
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._latest: Optional[PerceptionSample] = None

    def update(self, sample: PerceptionSample) -> None:
        """由订阅回调写入最新感知结果。"""
        with self._lock:
            self._latest = sample

    def get_latest(self) -> Optional[PerceptionSample]:
        """由控制循环读取最近一次感知结果。"""
        with self._lock:
            return self._latest


class VelocityPublisher(Node):
    """
    独立的 cmd_vel 发布节点。

    之所以单独做成一个 Node，而不是把发布器塞到 RobotClass 里，
    是为了让 RobotClass 只保留“行为逻辑”，把 ROS 发布细节封装在这里。
    """

    def __init__(self) -> None:
        super().__init__("cmd_vel_publisher")
        self.publisher_ = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)

    def publish_velocity(self, linear_x: float, angular_z: float) -> None:
        """发布底盘速度命令。"""
        msg = Twist()
        # 一维的线速度
        msg.linear.x = float(linear_x)
        # Z 为轴的角度，顺时针为正，逆时针为负？
        msg.angular.z = float(angular_z)
        self.publisher_.publish(msg)

    def stop(self) -> None:
        """统一停车接口，避免各处重复写 0 速度。"""
        self.publish_velocity(0.0, 0.0)


class RobotClass:
    """
    机器人局部执行器。

    现在它不再自己读相机、不再自己提中心线，
    而是只消费下游感知节点给的 perception_result。

    其职责变成：
    1. 在收到一次 move 指令后持续读取最新感知结果
    2. 根据 angle_error 发布 cmd_vel 保持居中
    3. 根据 path_type 判断是否阻塞 / 是否到达路口
    4. 向上层返回 hit 或 moved
    """

    def __init__(self, base_info: dict, perception_buffer: PerceptionBuffer, velocity_publisher: VelocityPublisher) -> None:
        # 初始化静态地图和起始位置
        self.base_map = base_info.get("base_map")
        self.pos: Cell = base_info.get("start") # type: ignore
        self.target_pos: Optional[Cell] = None # UPDATE: 设定一个 target_pos 来记录 move 指令里要求的目标格
        self.heading: str = base_info.get("heading", "N") # UPDATE:固定地图上小车的朝向（使用“N”, “S”, “E”, “W”）
        # 初始化感知缓存和速度发布者
        self.perception_buffer = perception_buffer
        self.velocity_publisher = velocity_publisher

    def get_pos(self) -> Cell:
        return self.pos

    def _road_blocked(self, sample: PerceptionSample) -> bool:
        """
        根据感知结果判断前方是否阻塞。

        这里先采用最简单的协议：只要 path_type == blocked，
        就认为当前 move 无法继续，向上层汇报 hit。
        """
        return sample.path_type == "blocked"

    def _keep_center(self, sample: PerceptionSample) -> None:
        """
        使用感知输出的 angle_error 做一个简单的 P 控制。

        这里默认：
        - angle_error > 0 表示需要朝某一侧修正
        - angle_error < 0 表示需要朝另一侧修正

        速度策略也先保持简单：
        - straight: 直路快一点
        - junction: 路口慢一点
        - unknown: 更保守

        你后面可以把它换成更完整的控制器，例如：
        - PD 控制
        - 根据误差大小动态降速
        - 对不同 move_dir 采用不同过路口策略
        """
        angle_error = float(sample.angle_error)
        # 这里两次比较，将修正角度控制在 [-MAX_ANGULAR_Z, MAX_ANGULAR_Z] 
        angular_z = max(-MAX_ANGULAR_Z, min(MAX_ANGULAR_Z, ANGLE_GAIN * angle_error))

        if sample.path_type == "straight":
            linear_x = LINEAR_SPEED_STRAIGHT
        elif sample.path_type == "junction":
            linear_x = LINEAR_SPEED_JUNCTION
        else:
            linear_x = LINEAR_SPEED_UNKNOWN

        self.velocity_publisher.publish_velocity(linear_x, angular_z)

    def _wait_for_fresh_perception(self) -> Optional[PerceptionSample]:
        """
        获取一份最新的的感知数据。

        如果当前没有任何感知结果，或者最新结果已经超时，
        则先停车并返回 None，调用者应继续等待。
        这样可以避免感知链断开时机器人继续沿旧控制输出行驶。
        """
        sample = self.perception_buffer.get_latest()
        if sample is None or sample.is_stale:
            self.velocity_publisher.stop()
            return None
        return sample

    def move(self, move_dir: str) -> str:
        """
        站在当前节点上，先执行转向再尝试直行。
        执行一次“从当前节点走向下一个节点”的局部闭环。

        Args:
            move_dir: 离散方向指令，"U", "D", "L", "R" 分别表示向上/下/左/右移动一个格
        Returns:
        - 返回 "moved"：说明 robot 认为自己已经到达下一个路口节点
        - 返回 "hit"：说明 robot 认为前方被阻塞，无法完成本次 move
        """
        log(f"尝试向 {move_dir} 移动")
        # NODE 先根据车的绝对朝向和目标绝对方向算出需要的相对转向，并执行转向动作。
        turn = relative_turn(self.heading, move_dir)
        if turn != "F":
            self.move_turn(turn)

        start_time = time.time()
        junction_frames = 0
        sleep_sec = 1.0 / CONTROL_HZ
        
        # 沿路中线直行
        while True:
            #  循环获取最新的感知数据
            sample = self._wait_for_fresh_perception()
            if sample is None:
                log("等待新的感知消息")
                time.sleep(sleep_sec)
                continue

            if self._road_blocked(sample):
                self.velocity_publisher.stop()
                log("前方道路阻塞，停止前进")
                return "hit"

            # 核心函数：根据最新的感知结果调整速度，保持居中
            self._keep_center(sample)

            # TODO: 这里的路口检测可以改进，加一个间断允许，间断到一定次数再重置计数
            if sample.path_type == "junction":
                junction_frames += 1
            else:
                junction_frames = 0
            # TODO：连续帧限制可以调一下
            if junction_frames >= JUNCTION_CONFIRM_FRAMES and (time.time() - start_time) >= MIN_TRACKING_TIME_SEC:
                self.velocity_publisher.stop()
                log("确认到达路口节点")
                return "moved"

            time.sleep(sleep_sec)

    def move_back(self) -> None:
        """
        当前先保留一个最小实现：遇到障碍物时先停车。

        后续如果你希望真做“轻微回退”，可以在这里加入：
        - 短时间负线速度
        - 或转为更精细的 recovery 行为
        但在当前阶段，先停止通常比盲目后退更安全。
        """
        self.velocity_publisher.stop()
        self.move_turn("B")
        self.move("") 

    def move_turn(self, turn_dir: str) -> None:
        """
        转向的函数，转向后更新车的朝向 self.heading
        
        Args:
            turn_dir: 转向方向，"L" , "R", "B" 分别表示左转、右转、掉头
        """
        if turn_dir not in _TURN_STEP:
            log(f"ERROR: 未知的转向指令: {turn_dir}")
            return

        if turn_dir == "L":
            # TODO(user): 在这里实现左转 90° 的底盘控制（开环定时 / 视觉收敛）
            pass
        elif turn_dir == "R":
            # TODO(user): 在这里实现右转 90° 的底盘控制
            pass
        elif turn_dir == "B":
            # TODO(user): 在这里实现掉头 180° 的底盘控制
            pass

        # UPDATE: 转向完成后更新车体朝向。无论上面用哪种底盘控制实现，
        # heading 都按相对转向量在罗盘上步进，供下一次 move 计算相对转向用。
        old_heading = self.heading
        self.heading = heading_after_turn(self.heading, turn_dir)
        log(f"转向 {turn_dir}: heading {old_heading} -> {self.heading}")



    def quit(self) -> None:
        """退出前确保停车。"""
        self.velocity_publisher.stop()


class RobotStatusPublisher(Node):
    """
    从 status_queue 中取出状态消息，并发布到 robot_status 话题。

    - robot_worker 只管产生状态
    - ROS 节点只管把状态发出去
    """

    def __init__(self, status_queue: Queue):
        super().__init__("robot_status_publisher")
        self.publisher_ = self.create_publisher(String, "robot_status", 10)
        self.timer = self.create_timer(0.1, self.timer_callback)
        self.status_queue = status_queue

    def timer_callback(self) -> None:
        try:
            data = self.status_queue.get_nowait()
        except Empty:
            return

        if data:
            msg = String()
            msg.data = data
            self.publisher_.publish(msg)
            self.get_logger().info(f"RobotStatusPublisher: published {data}")


class ControllerSubscriber(Node):
    """
    订阅上层 controller 发送的离散控制消息。

    消息格式仍然保持之前的 JSON String 协议，例如：
    {"type": "move", "dir": "U"}
    {"type": "stop"}
    """

    def __init__(self, control_queue: Queue):
        super().__init__("controller_subscriber")
        self.subscription = self.create_subscription(
            String,
            "controller",
            self.listener_callback,
            10,
        )
        self.control_queue = control_queue

    def listener_callback(self, msg: String) -> None:
        self.control_queue.put(msg.data)
        self.get_logger().info(f"ControllerSubscriber: received {msg.data}")


class PerceptionSubscriber(Node):
    """
    订阅下游感知功能包发布的 perception_result。

    当前约定消息体仍然用 JSON String，至少包含：
    {
        "angle_error": <float>,
        "path_type": "straight" | "junction" | "blocked" | ...
    }

    后面若要扩展 confidence / target_point / stamp，
    可以继续往 JSON 里加字段，这里再按需解析即可。
    """

    def __init__(self, perception_buffer: PerceptionBuffer):
        super().__init__("perception_subscriber")
        self.perception_buffer = perception_buffer
        self.subscription = self.create_subscription(
            String,
            PERCEPTION_TOPIC,
            self.listener_callback,
            10,
        )

    def listener_callback(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warning(f"Invalid perception message: {msg.data}")
            return

        angle_error = data.get("angle_error")
        path_type = data.get("path_type")
        if angle_error is None or path_type is None:
            self.get_logger().warning(f"Missing perception fields: {msg.data}")
            return

        try:
            sample = PerceptionSample(
                angle_error=float(angle_error),
                path_type=str(path_type),
                stamp=time.time(),
            )
        except (TypeError, ValueError):
            self.get_logger().warning(f"Bad perception payload: {msg.data}")
            return

        self.perception_buffer.update(sample)


async def robot_worker(
    control_queue: Queue,
    status_queue: Queue,
    perception_buffer: PerceptionBuffer,
    velocity_publisher: VelocityPublisher,
) -> None:
    """
    机器人主执行循环。

    1. 启动时向 controller 发送 hello
    2. 等待上层 move/stop 指令
    3. 调用 RobotClass.move() 执行一次局部移动
    4. 将结果转换成 hit/moved 状态再发回上层
    """

    def send_msg(msg: dict) -> bool:
        try:
            status_queue.put(json.dumps(msg))
            return True
        except Exception as err:
            log(f"ERROR:failed to push status message: {err}")
            return False

    hello = {
        "type": "hello",
        "rows": ROWS,
        "cols": COLS,
        "start": [START_POS[0], START_POS[1]],
        "base_map": BASE_MAP,
    }

    robot = RobotClass(hello, perception_buffer, velocity_publisher)
    send_msg(hello)

    try:
        while True:
            try:
                data = control_queue.get_nowait()
            except Empty:
                await asyncio.sleep(0.01)
                continue

            try:
                msg = json.loads(data)
            except json.JSONDecodeError:
                log(f"invalid control message (not json): {data}")
                continue

            mtype = msg.get("type")
            log(f"收到控制器消息: {msg}")

            if mtype == "stop":
                velocity_publisher.stop()
                send_msg({"type": "bye"})
                break

            if mtype == "move":
                move_dir = msg.get("dir") 
                if move_dir not in DIR_TO_DELTA:
                    log(f"invalid move dir: {move_dir}")
                    continue
                
                robot.target_pos: Cell = apply_dir(robot.get_pos(), move_dir) # type: ignore
                #Cell = Tuple[int, int]
                send_msg({"type": "boardcast", "dir": move_dir, "target_pos": robot.target_pos, "heading": robot.heading}) # UPDATE: 这里发送目标格和当前朝向，供上层 controller 调试观察

                # 核心的 move 函数调用
                move_result = robot.move(move_dir)
                send_msg({"type": "boardcast", "dir": move_dir, "target_pos": robot.target_pos, "heading": robot.heading}) # UPDATE: 这里发送目标格和当前朝向，供上层 controller 调试观察


                if move_result == "hit":
                    robot.move_back()
                    send_msg({"type": "hit", "kind": "obstacle", "pos": list(robot.get_pos())})
                elif move_result == "moved":
                    robot.pos = robot.target_pos  # UPDATE: 这里改用直接在前面设定一个 target_pos
                    send_msg({"type": "moved", "pos": list(robot.get_pos())})
                continue

            log(f"unknown control message type: {mtype}")
    finally:
        robot.quit()


async def async_main() -> None:
    """
    异步入口。

    - ROS MultiThreadedExecutor 在后台线程 spin
    - 业务逻辑 robot_worker 在 asyncio 任务里运行

    这样既能保留 ROS 回调，也能保留当前 queue + worker 的控制结构。
    """
    status_queue = Queue()
    control_queue = Queue()
    perception_buffer = PerceptionBuffer()

    rclpy.init()
    robot_status_publisher = RobotStatusPublisher(status_queue)
    controller_subscriber = ControllerSubscriber(control_queue)
    perception_subscriber = PerceptionSubscriber(perception_buffer)
    velocity_publisher = VelocityPublisher()

    executor = MultiThreadedExecutor()
    # 发布给上层 controller 的状态消息
    executor.add_node(robot_status_publisher) # UPDATE: 这里添加了地图状态的发布
    # 接收上层 controller 的离散控制指令
    executor.add_node(controller_subscriber)
    # 获取视觉感知数据
    executor.add_node(perception_subscriber)
    # 发布 cmd_vel 给 diff_driver_controller 然后再来控制 hardware_interface
    executor.add_node(velocity_publisher)

    spin_task = asyncio.create_task(asyncio.to_thread(executor.spin))
    robot_task = asyncio.create_task(
        robot_worker(control_queue, status_queue, perception_buffer, velocity_publisher)
    )

    try:
        await robot_task
    finally:
        executor.shutdown()
        robot_status_publisher.destroy_node()
        controller_subscriber.destroy_node()
        perception_subscriber.destroy_node()
        velocity_publisher.destroy_node()
        rclpy.shutdown()
        await spin_task


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
