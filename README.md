# Reality Check DITTO policy

This Python policy controls the Reality Check UR12e and Robotiq 2F-140 workcell. It uses the three current and goal RGB images, the instruction, and robot proprioception to locate parts, interpret placements, and plan joint motion.

## Policy and weights

`manifest.json` declares `policy.ditto:DittoPolicy` using the Reality Check schema-v3 class contract. The runtime calls `load()` before serving actions. The policy loads `demonstrations.json` for recorded motion references, `washer_profiles.json` for washer grasp, carry, and release settings, `post_demos.json` for M20 washer pickup retries, and `m12_tray_demos.json` for M12 washer pickup retries during multi-part tasks. The team generated and tested these libraries offline in the public simulator. The runtime reads them from `RC_WEIGHTS_DIR`, mounted at `/weights` in judging. During an episode it selects and adapts motions using RGB images, the instruction, and robot proprioception. It emits six joint increments and a gripper target, with short action chunks where appropriate. [Weights and model card](https://huggingface.co/jclinton1/reality-check-ditto-weights)

## Self-test

Clone this repository and obtain the weights snapshot in a separate directory. Run the commands below from the code repository root. In the published policy image the dependencies are already installed.

On Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "mujoco==4.0.1" numpy scipy opencv-python-headless fastapi uvicorn
.venv/bin/python -X utf8 scripts/selftest.py --weights ../reality-check-ditto-weights
```

On Windows PowerShell with Python 3.11:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install "mujoco==4.0.1" numpy scipy opencv-python-headless fastapi uvicorn
.venv\Scripts\python.exe -X utf8 scripts/selftest.py --weights ..\reality-check-ditto-weights
```

Use the directory containing the four downloaded JSON files if your paths differ. The self-test should end with `ALL PASS`.

## Approach and sources

- The controller adapts the idea from *DITTO: Demonstration Imitation by Trajectory Transformation* by Nick Heppert, Max Argus, Tim Welschehold, Thomas Brox, and Abhinav Valada. It maps verified simulator motion references to RGB-estimated part and fixture poses, uses inverse kinematics to apply them in the current scene, and generates an analytical motion when a suitable reference is unavailable. [DITTO paper](https://arxiv.org/abs/2403.15203)
- The compact UR12e kinematic model derives from the public Reality Check participant bundle's prepared UR12e model. The upstream kinematics are from Universal Robots' `ur_description` 4.4.1 at commit `0eb1a861f7772fceb38510d90fa2f98ec668070c`, under BSD-3-Clause. The gripper-frame and cell offsets come from the participant bundle, whose Robotiq articulation model derives from `personalrobotics/geodude_assets` at commit `f130a8f435ef7780fbc28014805c25cce6acd67b`, under BSD-2-Clause. [UR description source](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/0eb1a861f7772fceb38510d90fa2f98ec668070c) · [2F-140 model source](https://github.com/personalrobotics/geodude_assets/tree/f130a8f435ef7780fbc28014805c25cce6acd67b)
- Camera, fixture, and fastener constants follow the published cell and parts specifications. The participant bundle's fastener geometry derives from **SimReady Hardware** by Project Sim, revision `827f45cdffe63ae699351fdba58c50de73e4d40a`, licensed under CC BY 4.0. [Participant bundle](https://github.com/lucasucal/reality-check-contestants) · [SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware/tree/827f45cdffe63ae699351fdba58c50de73e4d40a) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
