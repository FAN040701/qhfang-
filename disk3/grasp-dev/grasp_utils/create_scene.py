import os
from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=False)
simulation_app = launcher.app

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.assets import ArticulationCfg, Articulation
from isaaclab_assets.robots.shadow_hand import SHADOW_HAND_CFG, MY_SHADOW_HAND_CFG
from isaaclab_assets import UR10_CFG
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

def create_scene():
    shadow_hand_cfg = SHADOW_HAND_CFG.replace(prim_path="/Root/shadow_hand").replace(
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={".*": 0.0},
        )
    )

    ur10_cfg = UR10_CFG.replace(prim_path="/Root/ur10")

    hand = Articulation(cfg=shadow_hand_cfg)
    ur10 = Articulation(cfg=ur10_cfg)

def run_simulator(sim: sim_utils.SimulationContext):
    """Runs the simulation loop."""
    
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0
    # Simulate physics
    while simulation_app.is_running():
        # reset
        if count % 250 == 0:
            # reset counters
            sim_time = 0.0
            count = 0
            
        sim.step()
        # update sim-time
        sim_time += sim_dt
        count += 1


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(gravity=(0.0, 0.0, 0.0))
    sim = SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view(eye=[1.5, 0.0, 1.0], target=[0.0, 0.0, 0.0])
    # Design scene
    create_scene()
    # Play the simulator
    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(sim)

if __name__ == "__main__":
    main()