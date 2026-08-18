import pathlib

### Task parameters
DATA_DIR = '<put your data dir here>'
BRUSH_2026_07_21_RAW_DIR = ("/data/lcx_workspace/ros2_ws/data_collect/2026-07-21")
BRUSH_2026_07_21_HDF5_DIR = ("/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-07-21_task")
BRUSH_2026_07_24_27_RAW_DIR = ("/data/lcx_workspace/ros2_ws/data_collect")
BRUSH_2026_07_24_27_HDF5_DIR = (
    "/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-07-24_27_dualpool_task"
)
BRUSH_2026_08_03_RAW_DIR = ("/data/lcx_workspace/ros2_ws/data_collect")
BRUSH_2026_08_03_HDF5_DIR = (
    "/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-03_dualpool_task"
)
BRUSH_2026_08_04_RAW_DIR = ("/data/lcx_workspace/ros2_ws/data_collect")
BRUSH_2026_08_04_HDF5_DIR = (
    "/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-04_dualpool_task"
)
BRUSH_2026_08_05_RAW_DIR = ("/data/lcx_workspace/ros2_ws/data_collect")
BRUSH_2026_08_05_HDF5_DIR = (
    "/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-05_dualpool_task"
)
BRUSH_2026_08_05_CMD_DELTA_HDF5_DIR = (
    "/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-05_dualpool_cmd_delta"
)
# 三相机主线（无 scan_2d）：pool + pool1 + paper_aruco，原始数据在 /data/yanjie/data_collect
BRUSH_2026_08_12_DUALPOOL_PAPER_RAW_DIR = "/data/yanjie/data_collect"
# 训练主路径；若数据仍在 LcxDisk，可改回 /media/shugen/LcxDisk/yanjie/act/brush_hdf5/...
BRUSH_2026_08_12_DUALPOOL_PAPER_CMD_DELTA_HDF5_DIR = (
    "/data/yanjie/act/brush_hdf5/2026-08-12_dualpool_paper_cmd_delta"
)
BRUSH_RAW_DATA_DIR = '/data/lcx_workspace/ros2_ws/data_collect/2026-06-15'
BRUSH_HDF5_DATA_DIR = '/media/shugen/LcxDisk/yanjie/act/brush_hdf5/task0_only_46'
DRAW_TRIANGLE_RAW_DATA_DIR = '/media/shugen/LcxDisk/yanjie/act/draw_triangle_raw/DrawTriangle-v1/motionplanning'
DRAW_TRIANGLE_HDF5_DATA_DIR = '/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5'
DRAW_TRIANGLE_MULTICAM_HDF5_DATA_DIR = '/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5_multicam'
DRAW_TRIANGLE_REALCAM_HDF5_DATA_DIR = '/media/shugen/LcxDisk/yanjie/act/draw_triangle_hdf5_realcam'

def count_contiguous_episodes(dataset_dir, default):
    dataset_dir = pathlib.Path(dataset_dir)
    count = 0
    try:
        while (dataset_dir / f'episode_{count}.hdf5').exists():
            count += 1
    except PermissionError:
        # Unreadable dirs (e.g. another user's disk) must not fail import.
        return default
    return count or default

TASK_CONFIGS = {
    'brush_tool_pose_2026_06_15': {
        'dataset_dir': BRUSH_HDF5_DATA_DIR,
        'raw_dataset_dir': BRUSH_RAW_DATA_DIR,
        'num_episodes': 46,
        'episode_len': None,
        'state_dim': 6,
        'camera_names': ['pool', 'scan_2d', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
        'num_tasks': 16,
    },
    'brush_tool_pose_2026_07_21': {
        'dataset_dir': BRUSH_2026_07_21_HDF5_DIR,
        'raw_dataset_dir': BRUSH_2026_07_21_RAW_DIR,
        'num_episodes': count_contiguous_episodes(BRUSH_2026_07_21_HDF5_DIR, 1000),
        'episode_len': None,
        'state_dim': 6,
        'camera_names': ['pool', 'scan_2d', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
        'num_tasks': 16,
    },
    # Dual melt-pool (+ scan_2d + paper): 2026-07-24/15-41-54 .. 2026-07-27/10-29-50
    'brush_tool_pose_2026_07_24_27_dualpool': {
        'dataset_dir': BRUSH_2026_07_24_27_HDF5_DIR,
        'raw_dataset_dir': BRUSH_2026_07_24_27_RAW_DIR,
        'num_episodes': count_contiguous_episodes(BRUSH_2026_07_24_27_HDF5_DIR, 21),
        'episode_len': None,
        'state_dim': 6,
        'camera_names': ['pool', 'pool1', 'scan_2d', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
        'num_tasks': 16,
    },
    # Dual melt-pool: 2026-08-03/15-22-27 .. 2026-08-03/17-49-49
    'brush_tool_pose_2026_08_03_dualpool': {
        'dataset_dir': BRUSH_2026_08_03_HDF5_DIR,
        'raw_dataset_dir': BRUSH_2026_08_03_RAW_DIR,
        'num_episodes': count_contiguous_episodes(BRUSH_2026_08_03_HDF5_DIR, 26),
        'episode_len': None,
        'state_dim': 6,
        'camera_names': ['pool', 'pool1', 'scan_2d', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
        'num_tasks': 16,
    },
    # Dual melt-pool: 2026-08-04/15-28-14 .. 2026-08-04/15-52-41
    'brush_tool_pose_2026_08_04_dualpool': {
        'dataset_dir': BRUSH_2026_08_04_HDF5_DIR,
        'raw_dataset_dir': BRUSH_2026_08_04_RAW_DIR,
        'num_episodes': count_contiguous_episodes(BRUSH_2026_08_04_HDF5_DIR, 10),
        'episode_len': None,
        'state_dim': 6,
        'camera_names': ['pool', 'pool1', 'scan_2d', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
        'num_tasks': 1,
    },
    # Dual melt-pool + command_state recorded: 2026-08-05/14-09-53 .. 2026-08-05/14-40-19
    # Minimal path still uses tool_pose -> next_tcp_pose (same as 08-04).
    'brush_tool_pose_2026_08_05_dualpool': {
        'dataset_dir': BRUSH_2026_08_05_HDF5_DIR,
        'raw_dataset_dir': BRUSH_2026_08_05_RAW_DIR,
        'num_episodes': count_contiguous_episodes(BRUSH_2026_08_05_HDF5_DIR, 28),
        'episode_len': None,
        'state_dim': 6,
        'camera_names': ['pool', 'pool1', 'scan_2d', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
        'num_tasks': 1,
    },
    # Command-delta supervision from robot_command_state.csv:
    # action[t] = command_tcp[t+1] - actual_tcp[t], images + delta (+ qpos=actual for ACT state).
    'brush_tool_pose_2026_08_05_dualpool_cmd_delta': {
        'dataset_dir': BRUSH_2026_08_05_CMD_DELTA_HDF5_DIR,
        'raw_dataset_dir': BRUSH_2026_08_05_RAW_DIR,
        'num_episodes': count_contiguous_episodes(BRUSH_2026_08_05_CMD_DELTA_HDF5_DIR, 28),
        'episode_len': None,
        'state_dim': 6,
        'camera_names': ['pool', 'pool1', 'scan_2d', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
        'num_tasks': 1,
        'action_semantics': 'command_tcp_delta_from_actual',
    },
    # 三相机主线（无 scan_2d）：pool + pool1 + paper_aruco，command-delta
    'brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta': {
        'dataset_dir': BRUSH_2026_08_12_DUALPOOL_PAPER_CMD_DELTA_HDF5_DIR,
        'raw_dataset_dir': BRUSH_2026_08_12_DUALPOOL_PAPER_RAW_DIR,
        'num_episodes': count_contiguous_episodes(
            BRUSH_2026_08_12_DUALPOOL_PAPER_CMD_DELTA_HDF5_DIR, 1
        ),
        'episode_len': None,
        'state_dim': 6,
        'camera_names': ['pool', 'pool1', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
        'num_tasks': 1,
        'action_semantics': 'command_tcp_delta_from_actual',
    },
    'draw_triangle_motionplanning': {
        'dataset_dir': DRAW_TRIANGLE_HDF5_DATA_DIR,
        'raw_dataset_dir': DRAW_TRIANGLE_RAW_DATA_DIR,
        'num_episodes': count_contiguous_episodes(DRAW_TRIANGLE_HDF5_DATA_DIR, 1000),
        'episode_len': None,
        'state_dim': 7,
        'camera_names': ['base_camera'],
        'action_offset': 0,
        'real_robot_eval': False,
    },
    'draw_triangle_motionplanning_multicam': {
        'dataset_dir': DRAW_TRIANGLE_MULTICAM_HDF5_DATA_DIR,
        'raw_dataset_dir': DRAW_TRIANGLE_RAW_DATA_DIR,
        'num_episodes': count_contiguous_episodes(DRAW_TRIANGLE_MULTICAM_HDF5_DATA_DIR, 1000),
        'episode_len': None,
        'state_dim': 7,
        'camera_names': ['base_camera', 'left_camera', 'right_camera'],
        'action_offset': 0,
        'real_robot_eval': False,
    },
    'draw_triangle_motionplanning_realcam': {
        'dataset_dir': DRAW_TRIANGLE_REALCAM_HDF5_DATA_DIR,
        'raw_dataset_dir': DRAW_TRIANGLE_RAW_DATA_DIR,
        'num_episodes': count_contiguous_episodes(DRAW_TRIANGLE_REALCAM_HDF5_DATA_DIR, 1000),
        'episode_len': None,
        'state_dim': 7,
        'camera_names': ['pool', 'scan_2d', 'paper_aruco'],
        'action_offset': 0,
        'real_robot_eval': False,
    },
}

SIM_TASK_CONFIGS = {
    'sim_transfer_cube_scripted':{
        'dataset_dir': '/media/shugen/LcxDisk/episodes',
        # episode_35.hdf5 is truncated on this disk, and episode_36+ are missing.
        'num_episodes': 35,
        'episode_len': 400,
        'state_dim': 14,
        'camera_names': ['top']
    },

    'sim_transfer_cube_human':{
        'dataset_dir': DATA_DIR + '/sim_transfer_cube_human',
        'num_episodes': 50,
        'episode_len': 400,
        'state_dim': 14,
        'camera_names': ['top']
    },

    'sim_insertion_scripted': {
        'dataset_dir': DATA_DIR + '/sim_insertion_scripted',
        'num_episodes': 50,
        'episode_len': 400,
        'state_dim': 14,
        'camera_names': ['top']
    },

    'sim_insertion_human': {
        'dataset_dir': DATA_DIR + '/sim_insertion_human',
        'num_episodes': 50,
        'episode_len': 500,
        'state_dim': 14,
        'camera_names': ['top']
    },
}

### Simulation envs fixed constants
DT = 0.02
JOINT_NAMES = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
START_ARM_POSE = [0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239,  0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239]

XML_DIR = str(pathlib.Path(__file__).parent.resolve()) + '/assets/' # note: absolute path

# Left finger position limits (qpos[7]), right_finger = -1 * left_finger
MASTER_GRIPPER_POSITION_OPEN = 0.02417
MASTER_GRIPPER_POSITION_CLOSE = 0.01244
PUPPET_GRIPPER_POSITION_OPEN = 0.05800
PUPPET_GRIPPER_POSITION_CLOSE = 0.01844

# Gripper joint limits (qpos[6])
MASTER_GRIPPER_JOINT_OPEN = 0.3083
MASTER_GRIPPER_JOINT_CLOSE = -0.6842
PUPPET_GRIPPER_JOINT_OPEN = 1.4910
PUPPET_GRIPPER_JOINT_CLOSE = -0.6213

############################ Helper functions ############################

MASTER_GRIPPER_POSITION_NORMALIZE_FN = lambda x: (x - MASTER_GRIPPER_POSITION_CLOSE) / (MASTER_GRIPPER_POSITION_OPEN - MASTER_GRIPPER_POSITION_CLOSE)
PUPPET_GRIPPER_POSITION_NORMALIZE_FN = lambda x: (x - PUPPET_GRIPPER_POSITION_CLOSE) / (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE)
MASTER_GRIPPER_POSITION_UNNORMALIZE_FN = lambda x: x * (MASTER_GRIPPER_POSITION_OPEN - MASTER_GRIPPER_POSITION_CLOSE) + MASTER_GRIPPER_POSITION_CLOSE
PUPPET_GRIPPER_POSITION_UNNORMALIZE_FN = lambda x: x * (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE) + PUPPET_GRIPPER_POSITION_CLOSE
MASTER2PUPPET_POSITION_FN = lambda x: PUPPET_GRIPPER_POSITION_UNNORMALIZE_FN(MASTER_GRIPPER_POSITION_NORMALIZE_FN(x))

MASTER_GRIPPER_JOINT_NORMALIZE_FN = lambda x: (x - MASTER_GRIPPER_JOINT_CLOSE) / (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE)
PUPPET_GRIPPER_JOINT_NORMALIZE_FN = lambda x: (x - PUPPET_GRIPPER_JOINT_CLOSE) / (PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE)
MASTER_GRIPPER_JOINT_UNNORMALIZE_FN = lambda x: x * (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE) + MASTER_GRIPPER_JOINT_CLOSE
PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN = lambda x: x * (PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE) + PUPPET_GRIPPER_JOINT_CLOSE
MASTER2PUPPET_JOINT_FN = lambda x: PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN(MASTER_GRIPPER_JOINT_NORMALIZE_FN(x))

MASTER_GRIPPER_VELOCITY_NORMALIZE_FN = lambda x: x / (MASTER_GRIPPER_POSITION_OPEN - MASTER_GRIPPER_POSITION_CLOSE)
PUPPET_GRIPPER_VELOCITY_NORMALIZE_FN = lambda x: x / (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE)

MASTER_POS2JOINT = lambda x: MASTER_GRIPPER_POSITION_NORMALIZE_FN(x) * (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE) + MASTER_GRIPPER_JOINT_CLOSE
MASTER_JOINT2POS = lambda x: MASTER_GRIPPER_POSITION_UNNORMALIZE_FN((x - MASTER_GRIPPER_JOINT_CLOSE) / (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE))
PUPPET_POS2JOINT = lambda x: PUPPET_GRIPPER_POSITION_NORMALIZE_FN(x) * (PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE) + PUPPET_GRIPPER_JOINT_CLOSE
PUPPET_JOINT2POS = lambda x: PUPPET_GRIPPER_POSITION_UNNORMALIZE_FN((x - PUPPET_GRIPPER_JOINT_CLOSE) / (PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE))

MASTER_GRIPPER_JOINT_MID = (MASTER_GRIPPER_JOINT_OPEN + MASTER_GRIPPER_JOINT_CLOSE)/2
