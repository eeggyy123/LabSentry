"""
# 控制器说明

## class
1. PathPlanner: 核心控制器
    > 通过 put 操作 control_queue 将要发布的指令传给 ControlPublisher
    > 通过 get 操作 status_queue 接收机器人状态用于路径规划
2. ControlPublisher: 发布控制器的指令
    > 通过 get 操作 control_queue 获取要发布的指令,并发布到 controller 话题
3. RobotStatusSubscriber: 订阅机器人的状态
    > 通过 put 操作 status_queue 把 robot_status 话题的数据接收

## 通信相关

节点之间统一使用类型为 std_msgs.msg.String 的 json 进行信息交换

基本格式为：{"type": ... }
根据 "type" 解析出指令类型后，可以获取 json 里的其他数据进行操作

"""

import asyncio, json
from queue import Queue, Empty

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from rclpy.executors import MultiThreadedExecutor

from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple


# 网格中的一个单元格，表示为 (row, col)
Cell = Tuple[int, int]

# 两个相邻单元格形成的一条“无向边”
# 通过排序归一化后，(A, B) 与 (B, A) 等价
Edge = Tuple[Cell, Cell]

# 允许的离散动作：上/下/左/右
# 每个动作对应 (dr, dc) 的增量
DIRECTIONS: List[Tuple[str, int, int]] = [
    ("U", -1, 0),
    ("D", 1, 0),
    ("L", 0, -1),
    ("R", 0, 1),
]

# 方向字符串到增量的映射，方便快速计算目标格
DIR_TO_DELTA = {name: (dr, dc) for name, dr, dc in DIRECTIONS}


class PathPlanner:
    """
    基于“边前沿”的网格探索规划器

    核心思想：
    - 不因为一次障碍命中就粗暴封死整片区域。
    - 以“边”为单位记录已探测/已阻塞信息，减少误剪枝。
    """

    def __init__(self, base_map: List[List[int]], start_pos: Cell):
        # 复制静态地图（当前约定：0 可通行，2 墙）
        self.base_map = [row[:] for row in base_map]
        self.rows = len(base_map)
        self.cols = len(base_map[0])
        self.start_pos = start_pos

        # 记录机器人真实到达过的格子（用于启发式）
        self.visited_cells: Set[Cell] = {start_pos}

        # 运行时确认阻塞的边
        self.blocked_edges: Set[Edge] = set()

        # 运行时确认通行成功的边
        self.cleared_edges: Set[Edge] = set()

    def _in_bounds(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _is_static_free(self, cell: Cell) -> bool:
        if not self._in_bounds(cell):
            return False
        return self.base_map[cell[0]][cell[1]] == 0

    def _is_walkable(self, cell: Cell) -> bool:
        """
        判断单元格在当前运行时是否可走。

        规则：
        - 先满足静态可通行。
        - 若该格所有静态邻边都已被标记阻塞，则视为“被封死”。
        - 这样可避免单方向命中后过度剪枝。
        """
        if not self._is_static_free(cell):
            return False
        has_candidate_edge = False
        for nb in self._neighbors(cell):
            has_candidate_edge = True
            if self._edge_key(cell, nb) not in self.blocked_edges:
                return True
        return not has_candidate_edge

    def _neighbors(self, cell: Cell) -> List[Cell]:
        """返回静态地图下的四邻接可通行格。"""
        r, c = cell
        out: List[Cell] = []
        for _, dr, dc in DIRECTIONS:
            nb = (r + dr, c + dc)
            if self._in_bounds(nb) and self._is_static_free(nb):
                out.append(nb)
        return out

    def _edge_key(self, a: Cell, b: Cell) -> Edge:
        """无向边归一化。"""
        return (a, b) if a <= b else (b, a)

    def _dir_to(self, src: Cell, dst: Cell) -> str:
        """把相邻格转换成方向指令。"""
        dr = dst[0] - src[0]
        dc = dst[1] - src[1]
        for name, rr, cc in DIRECTIONS:
            if (dr, dc) == (rr, cc):
                return name
        raise ValueError(f"Non-adjacent move: {src} -> {dst}")

    def _unknown_neighbors(self, cell: Cell) -> List[Cell]:
        """
        返回当前格周围“尚未被边级别探索”的邻居。

        条件：
        - 邻居在当前运行时可走。
        - 对应边既不是 blocked 也不是 cleared。
        """
        out: List[Cell] = []
        for nb in self._neighbors(cell):
            if not self._is_walkable(nb):
                continue
            edge = self._edge_key(cell, nb)
            if edge in self.blocked_edges or edge in self.cleared_edges:
                continue
            out.append(nb)
        return out

    def _shortest_path(self, start: Cell, is_goal: Callable[[Cell], bool]) -> Optional[List[Cell]]:
        """
        基于 BFS 求最短路径。

        图约束：
        - 节点：静态可通行格。
        - 过滤：当前不可走格、被标阻塞边。
        """
        if is_goal(start):
            return []

        queue: Deque[Cell] = deque([start])
        parent: Dict[Cell, Optional[Cell]] = {start: None}

        while queue:
            curr = queue.popleft()
            for nb in self._neighbors(curr):
                if not self._is_walkable(nb):
                    continue
                if self._edge_key(curr, nb) in self.blocked_edges:
                    continue
                if nb in parent:
                    continue

                parent[nb] = curr
                if is_goal(nb):
                    # 反向回溯路径，再翻转为 start -> goal
                    path_rev = [nb]
                    p = curr
                    while p is not None and p != start:
                        path_rev.append(p)
                        p = parent[p]
                    if p == start:
                        path_rev.append(start)
                    path_rev.reverse()
                    # 返回时去掉起点，只保留后续节点
                    return path_rev[1:]
                queue.append(nb)
        return None

    def on_move_success(self, src: Cell, dst: Cell) -> None:
        """处理成功移动反馈。"""
        self.cleared_edges.add(self._edge_key(src, dst))
        self.visited_cells.add(dst)

    def on_hit(self, src: Cell, target: Cell, kind: str) -> None:
        """
        处理碰撞反馈。

        当前实现：只记录阻塞边。
        参数 kind 先保留，方便后续扩展不同命中策略。
        """
        if self._in_bounds(target):
            self.blocked_edges.add(self._edge_key(src, target))

    def plan(self, current_pos: Cell) -> Optional[str]:
        """
        规划下一步方向。

        优先级：
        1) 直接探索当前邻接未知边；
        2) BFS 去最近前沿（存在未知邻边的格子）；
        3) 若探索结束则返回起点。
        """
        local_unknown = self._unknown_neighbors(current_pos)
        if local_unknown:
            # 启发式排序：
            # - 优先未访问格；
            # - 再按到起点的曼哈顿距离打破平局。
            local_unknown.sort(
                key=lambda nb: (
                    nb in self.visited_cells,
                    abs(nb[0] - self.start_pos[0]) + abs(nb[1] - self.start_pos[1]),
                )
            )
            return self._dir_to(current_pos, local_unknown[0])

        path_to_frontier = self._shortest_path(
            current_pos, lambda cell: len(self._unknown_neighbors(cell)) > 0
        )
        if path_to_frontier:
            return self._dir_to(current_pos, path_to_frontier[0])

        if current_pos != self.start_pos:
            path_home = self._shortest_path(current_pos, lambda cell: cell == self.start_pos)
            if path_home:
                return self._dir_to(current_pos, path_home[0])
        return None


def apply_dir(src: Cell, dir_name: str) -> Cell:
    """将方向指令应用到当前格，得到目标格。"""
    dr, dc = DIR_TO_DELTA[dir_name]
    return (src[0] + dr, src[1] + dc)

class ControlPublisher(Node):
    """
    接收控制 worker 发出的指令并发布道 Topic: controller

    control_queue: 存放控制 worker 的指令的队列
    """
    def __init__(self, control_queue:Queue):
        super().__init__('control_publisher')
        self.publisher_ = self.create_publisher(String, 'controller', 10)
        timer_period = 0.01  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)

        self.control_queue = control_queue

    def timer_callback(self):
        """
        监听队列里的数据，如果不为空就发布控制指令
        """
        try:
            data = self.control_queue.get_nowait()
        except Empty:
            return

        if data:
            msg = String()
            msg.data = data
            self.publisher_.publish(msg)
            self.get_logger().info(f'ControlPublisher: {msg.data}')

class RobotStatusSubscriber(Node):
    """
    订阅 Topic: robot_status 的数据，把他放到机器人状态队列

    control_queue: 存放机器人状态的队列
    """

    def __init__(self, status_queue: Queue):
        super().__init__('robot_status_subscriber')
        self.subscription = self.create_subscription(
            String,
            'robot_status',
            self.listener_callback,
            10)
        self.subscription  # prevent unused variable warning
        self.status_queue = status_queue

    def listener_callback(self, msg:String):
        """
        Topic: robot_status 的数据放到给 controller 使用的队列里
        """

        data = msg.data
        self.status_queue.put(data)

        self.get_logger().info(f'RobotStatusSubscriber: {data}')


async def controller_worker(controller_queue: Queue, status_queue: Queue):
    """
    核心控制函数
    """

    # 1) 尝试获取启动握手信息, 接收初始地图信息
    while True:
        try:
            data = status_queue.get_nowait()
        except Empty:
            await asyncio.sleep(0.01)
            continue

        hello = json.loads(data)

        if hello.get("type") == "hello":
            break

    base_map = hello["base_map"]
    start_pos: Cell = (hello["start"][0], hello["start"][1])

    # 2) 初始化智能体和任务状态机
    agent = PathPlanner(base_map, start_pos)
    current_pos: Cell = start_pos

    while True:
        # 1. 规划下一步
        move_dir = agent.plan(current_pos)
        if move_dir is None:
            # 如果无后续动作：发送 stop 并结束
            data = json.dumps({"type": "stop"})
            controller_queue.put(data)
            break

        # 2. 发送 move 指令，并等待反馈
        src = current_pos
        target = apply_dir(src, move_dir)
        data = json.dumps({"type": "move", "dir": move_dir})
        controller_queue.put(data)

        # 遇到障碍物
        hit_obstacle = False
        # 等待反馈
        while True:
            try:
                data = status_queue.get_nowait()
            except Empty:
                await asyncio.sleep(0.01)
                continue

            msg:dict = json.loads(data)
            mtype = msg.get("type")

            # 碰到障碍物
            if mtype == "hit":
                kind = msg.get("kind", "")
                pos = msg.get("pos")
                if isinstance(pos, list) and len(pos) == 2:
                    hit_cell = (int(pos[0]), int(pos[1]))
                else:
                    # 回退策略：若消息缺 pos，则按目标格处理
                    hit_cell = target
                agent.on_hit(src, hit_cell, kind)

                if kind == "obstacle":
                    # 障碍命中通常后续还会收到一次 moved(退回)
                    hit_obstacle = True
                    continue
                # 墙体命中：结束当前 move 周期，回到外层重规划
                break 

            if mtype == "moved":
                pos = msg.get("pos")
                if not (isinstance(pos, list) and len(pos) == 2):
                    continue
                new_pos: Cell = (int(pos[0]), int(pos[1]))
                current_pos = new_pos

                if (not hit_obstacle) and new_pos == target:
                    # 标准前进成功
                    agent.on_move_success(src, new_pos)
                else:
                    # 退回或异常位姿更新：至少记录已到达
                    agent.visited_cells.add(new_pos)
                break

            if mtype == "bye":
                # 仿真端主动结束
                return

            else:
                if mtype is None:
                    print(f"Unknown message type: None, raw data: {data}")
                else:
                    # 跳过 controller 不需要的信息
                    print(f"Ignore message type: {mtype}, raw data: {data}")
                
                continue
                

        await asyncio.sleep(0.05)


async def async_main():
    """
    异步主函数
    """

    # 初始化队列
    controller_queue = Queue()
    status_queue = Queue()

    # 初始化 ros 和 ros 节点
    rclpy.init()
    control_publisher = ControlPublisher(controller_queue)
    robot_status_subscriber = RobotStatusSubscriber(status_queue)

    # 使用多线程的执行器
    executor = MultiThreadedExecutor()
    executor.add_node(control_publisher)
    executor.add_node(robot_status_subscriber)

    spin_task = asyncio.create_task(asyncio.to_thread(executor.spin))# executor.spin()是同步阻塞函数，所以要移到子线程，而且create_task只适用于异步函数
    logic_task = asyncio.create_task(controller_worker(controller_queue, status_queue))

    try:
        await logic_task
    finally:
        executor.shutdown()
        control_publisher.destroy_node()
        robot_status_subscriber.destroy_node()
        rclpy.shutdown()
        await spin_task



def main():
    """
    ros 入口函数，只能是同步函数
    """
    asyncio.run(async_main())


if __name__ == "__main__":
    main()