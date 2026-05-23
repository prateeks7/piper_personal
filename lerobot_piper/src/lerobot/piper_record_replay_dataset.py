"""Interactive Piper record/replay workflow that writes LeRobot episodes."""

from __future__ import annotations

import argparse
import json
import logging
import select
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np
from piper_control import piper_control, piper_init, piper_interface

from lerobot.replay_piper_trajectory_to_dataset import (
    ACTION_NAMES,
    DEFAULT_KD_GAINS,
    DEFAULT_KP_GAINS,
    REPLAY_HZ,
    build_action,
    build_hw_features,
    connect_cameras,
    create_or_resume_dataset,
    disconnect_cameras,
    load_trajectory,
    make_cameras,
    move_to_position,
    read_observation,
)
from lerobot.datasets.image_writer import safe_stop_image_writer
from lerobot.datasets.utils import build_dataset_frame
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.utils.robot_utils import busy_wait
from lerobot.utils.utils import init_logging

LOG = logging.getLogger(__name__)
RECORD_HZ = 100
GRIPPER_CLOSED = 0.0


class RawTerminal:
    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.old_settings = None

    def __enter__(self):
        self.old_settings = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *args):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def get_key(self) -> str | None:
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Interactively record a Piper trajectory, then replay it while "
            "capturing LeRobot dataset episodes."
        )
    )
    parser.add_argument("--trajectory-path", type=Path, required=True)
    parser.add_argument("--dataset-repo-id", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--can-port", default="can0")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--realsense-serial")
    parser.add_argument("--realsense-width", type=int, default=640)
    parser.add_argument("--realsense-height", type=int, default=480)
    parser.add_argument("--realsense-fps", type=int, default=30)
    parser.add_argument("--orbbec-index")
    parser.add_argument("--orbbec-width", type=int, default=640)
    parser.add_argument("--orbbec-height", type=int, default=480)
    parser.add_argument("--orbbec-fps", type=int, default=30)
    parser.add_argument(
        "--kp-gains",
        type=float,
        nargs=6,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        default=DEFAULT_KP_GAINS.tolist(),
    )
    parser.add_argument(
        "--kd-gains",
        type=float,
        nargs=6,
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        default=DEFAULT_KD_GAINS.tolist(),
    )
    return parser.parse_args()


def save_trajectory(path: Path, trajectory: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(trajectory, f, indent=2)


def replay_and_record_episode(
    *,
    robot: piper_interface.PiperInterface,
    controller: piper_control.MitJointPositionController,
    dataset,
    cameras: dict,
    task: str,
    can_port: str,
    trajectory_path: Path,
) -> None:
    trajectory = load_trajectory(trajectory_path, can_port)
    current_q = np.array(robot.get_joint_positions())
    start_q = np.array(trajectory[0]["q"][can_port])
    move_to_position(controller, current_q, start_q)
    robot.enable_gripper()
    time.sleep(0.5)

    replay_start = time.perf_counter()
    for sample in trajectory:
        target_t = sample["t"]
        while True:
            dt = target_t - (time.perf_counter() - replay_start)
            if dt <= 0:
                break
            busy_wait(min(dt, 0.001))

        action = build_action(sample, can_port)
        controller.command_joints([action[name] for name in ACTION_NAMES[:6]])
        robot.command_gripper(action["gripper.pos"], robot.gripper_effort_max)
        observation = read_observation(robot, cameras)

        frame = {
            **build_dataset_frame(dataset.features, observation, prefix="observation"),
            **build_dataset_frame(dataset.features, action, prefix="action"),
        }
        dataset.add_frame(frame, task=task)

    dataset.save_episode()
    LOG.info("Saved episode %s", dataset.num_episodes - 1)


@safe_stop_image_writer
def main() -> None:
    args = parse_args()
    init_logging()

    cameras = make_cameras(args)
    connect_cameras(cameras)

    robot = piper_interface.PiperInterface(args.can_port)
    robot.set_installation_pos(piper_interface.ArmInstallationPos.UPRIGHT)
    piper_init.reset_arm(
        robot,
        arm_controller=piper_interface.ArmController.MIT,
        move_mode=piper_interface.MoveMode.MIT,
    )
    piper_init.reset_gripper(robot)

    controller = piper_control.MitJointPositionController(
        robot,
        kp_gains=np.array(args.kp_gains, dtype=float),
        kd_gains=np.array(args.kd_gains, dtype=float),
        rest_position=piper_control.ArmOrientations.upright.rest_position,
    )

    dataset = create_or_resume_dataset(
        repo_id=args.dataset_repo_id,
        root=args.dataset_root,
        fps=args.fps,
        task=args.task,
        cameras=cameras,
        resume=args.dataset_root.joinpath(args.dataset_repo_id).exists(),
    )

    trajectory: list[dict] = []
    gripper_position = robot.gripper_angle_max
    recording = False
    start_time = 0.0
    dt = 1.0 / RECORD_HZ
    arm_enabled = True

    print("\nInteractive Piper -> LeRobot workflow")
    print(f"Trajectory file: {args.trajectory_path}")
    print(f"Dataset root: {args.dataset_root / args.dataset_repo_id}")
    print("  r: start/stop recording a fresh trajectory")
    print("  p: replay current trajectory and append one dataset episode")
    print("  o: open gripper")
    print("  c: close gripper")
    print("  q: quit\n")

    if args.trajectory_path.exists():
        try:
            trajectory = load_trajectory(args.trajectory_path, args.can_port)
            print(f"Loaded existing trajectory with {len(trajectory)} samples.")
        except Exception as exc:  # pylint: disable=broad-except
            print(f"Could not load existing trajectory: {exc}")

    try:
        with VideoEncodingManager(dataset):
            with RawTerminal() as term:
                while True:
                    key = term.get_key()

                    if key == "r":
                        if not recording:
                            robot.disable_arm()
                            robot.enable_gripper()
                            arm_enabled = False
                            recording = True
                            start_time = time.time()
                            trajectory = []
                            print("Recording started. Move the arm, then press 'r' again to stop.")
                        else:
                            recording = False
                            save_trajectory(args.trajectory_path, trajectory)
                            print(
                                f"Recording stopped. Saved {len(trajectory)} samples to {args.trajectory_path}"
                            )
                    elif key == "p":
                        if recording:
                            print("Stop recording first.")
                        elif not trajectory and not args.trajectory_path.exists():
                            print("No trajectory available. Record one first.")
                        else:
                            if not arm_enabled:
                                piper_init.reset_arm(
                                    robot,
                                    arm_controller=piper_interface.ArmController.MIT,
                                    move_mode=piper_interface.MoveMode.MIT,
                                )
                                arm_enabled = True
                            controller.start()
                            print("Replaying trajectory and recording one LeRobot episode...")
                            replay_and_record_episode(
                                robot=robot,
                                controller=controller,
                                dataset=dataset,
                                cameras=cameras,
                                task=args.task,
                                can_port=args.can_port,
                                trajectory_path=args.trajectory_path,
                            )
                            print("Episode appended.")
                    elif key == "o":
                        gripper_position = robot.gripper_angle_max
                        robot.command_gripper(gripper_position, robot.gripper_effort_max)
                        print("Gripper open.")
                    elif key == "c":
                        gripper_position = GRIPPER_CLOSED
                        robot.command_gripper(gripper_position, robot.gripper_effort_max)
                        print("Gripper closed.")
                    elif key == "q":
                        print("\nExiting.")
                        break

                    if recording:
                        sample = {
                            "t": time.time() - start_time,
                            "q": {args.can_port: list(robot.get_joint_positions())},
                            "gripper": {args.can_port: gripper_position},
                        }
                        trajectory.append(sample)

                    time.sleep(dt)
    finally:
        try:
            controller.stop()
        except Exception:  # pylint: disable=broad-except
            pass
        robot.disconnect()
        disconnect_cameras(cameras)


if __name__ == "__main__":
    main()
