#!/usr/bin/env python3
"""独立验收评估节点（仅用于测试与录屏统计，不参与自瞄算法控制）。

订阅官方裁判话题 ``/rune/state``、``/rune/hit``、``/score``，实时统计四个考核阶段
（fixed / random_fixed / small / big，每阶段有效命中 5 靶即通过，各计 10 分，满分 40 分）
的完成进度、命中率与耗时，方便第四项考核验收。
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node

from robomini_interfaces.msg import RuneHit, RuneState, ScoreBoard


STAGE_NAMES = ("fixed", "random_fixed", "small", "big")


class StageEvaluator(Node):
    """四阶段击打考核实时计分与验收监视器。"""

    def __init__(self) -> None:
        super().__init__("stage_evaluator")
        self.declare_parameter("exit_when_all_passed", False)
        self.exit_when_all_passed = bool(self.get_parameter("exit_when_all_passed").value)

        self._mode_hits = [0, 0, 0, 0]
        self._passed = [False, False, False, False]
        self._total_score = 0
        self._penalty = 0
        self._balls_fired = 0
        self._current_mode = "fixed"
        self._all_done_logged = False

        self.create_subscription(RuneState, "/rune/state", self._on_state, 10)
        self.create_subscription(RuneHit, "/rune/hit", self._on_hit, 10)
        self.create_subscription(ScoreBoard, "/score", self._on_score, 10)
        self.create_timer(2.0, self._on_summary_timer)
        self.get_logger().info("stage_evaluator 已启动：等待四阶段击打验收（每阶段 5 靶 = 10 分，共 40 分）")

    def _on_state(self, msg: RuneState) -> None:
        self._current_mode = str(msg.mode)

    def _on_hit(self, msg: RuneHit) -> None:
        status = "VALID" if msg.valid else "INVALID"
        self.get_logger().info(
            f"[HIT] mode={self._current_mode} target={msg.target} {status} "
            f"+{msg.score}pts ball={msg.ball} speed={msg.speed:.2f}m/s"
        )

    def _on_score(self, msg: ScoreBoard) -> None:
        self._total_score = int(msg.total)
        self._penalty = int(msg.penalty)
        self._balls_fired = int(msg.balls_fired)
        hits = [int(v) for v in msg.mode_hits[:4]]
        for idx, cnt in enumerate(hits):
            if cnt >= 5 and not self._passed[idx]:
                self._passed[idx] = True
                self.get_logger().info(
                    f"=== 阶段通过 [{idx + 1}/4]: {STAGE_NAMES[idx]} (hits={cnt}, +10 考核分) ==="
                )
        self._mode_hits = hits

        if all(self._passed) and not self._all_done_logged:
            self._all_done_logged = True
            total_valid = sum(self._mode_hits)
            acc = 100.0 * total_valid / max(self._balls_fired, 1)
            self.get_logger().info(
                f"*** 四阶段全部通关 (40/40 分)！总得分={self._total_score} 扣分={self._penalty} "
                f"有效命中={total_valid}/{self._balls_fired} ({acc:.1f}%) ***"
            )
            if self.exit_when_all_passed:
                rclpy.shutdown()

    def _on_summary_timer(self) -> None:
        passed_cnt = sum(1 for p in self._passed if p)
        detail = " | ".join(
            f"{name}:{self._mode_hits[i]}/5({'PASS' if self._passed[i] else '..'})"
            for i, name in enumerate(STAGE_NAMES)
        )
        self.get_logger().info(
            f"[验收进度 {passed_cnt * 10}/40分] 当前={self._current_mode} | {detail} | "
            f"发球={self._balls_fired} 净得分={self._total_score}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = StageEvaluator()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
