import pybullet as p
import pybullet_data
import time
import random
import numpy as np
import gymnasium as gym
import torch
import pybullet_utils.bullet_client as bc

class PickupBlockEnvironment(gym.Env):

    def __init__(self, control = p.VELOCITY_CONTROL, render = True):
        super().__init__()

        self.control = control
        self.render = render

    def _get_obs(self):
        link_state = self.physicsClient.getLinkState(self.kukaId, 7)
        camera_pos = link_state[0]
        camera_orn = link_state[1]

        rot_matrix = self.physicsClient.getMatrixFromQuaternion(camera_orn)
        rot_matrix = np.array(rot_matrix).reshape(3, 3)

        forward = rot_matrix[:, 2]

        up = -rot_matrix[:, 1]

        camera_target = camera_pos + 0.1 * forward

        view_matrix = self.physicsClient.computeViewMatrix(
            cameraEyePosition=camera_pos,
            cameraTargetPosition=camera_target,
            cameraUpVector=up
        )

        fov, aspect, near, far = 60, 1.0, 0.01, 100
        projection_matrix = self.physicsClient.computeProjectionMatrixFOV(fov, aspect, near, far)


        width, height, rgb, depth, seg = self.physicsClient.getCameraImage(
            width=320, height=320,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix
        )

        return (rgb, depth, seg)

    def setup_simulation(self):
        self.physicsClient = bc.BulletClient(p.GUI if self.render else p.DIRECT)
        self.physicsClient.setAdditionalSearchPath(pybullet_data.getDataPath())

        self.physicsClient.setGravity(0, 0, -9.81)

        self.planeId = self.physicsClient.loadURDF("plane.urdf")

        self.kukaStartPos = [0, 0, 0]
        self.kukaStartOrientation = self.physicsClient.getQuaternionFromEuler([0, 0, 0])
        self.kukaId = self.physicsClient.loadSDF("kuka_iiwa/kuka_with_gripper.sdf")[0]

        self.boxId = self.physicsClient.loadURDF("cube_small.urdf", [1, 0, 0.04])
        self.physicsClient.changeVisualShape(self.boxId, -1, rgbaColor=[1, 0, 0, 1])
        self.boxStartOrientation = self.physicsClient.getQuaternionFromEuler([0, 0, 0])

        self.action_space = gym.spaces.Dict(
            {
                f"joint{i}" : gym.spaces.Box(-10,10) for i in range(0,14)
            }
        )

    def _reset_simulation(self):
        self.physicsClient.resetBasePositionAndOrientation(self.kukaId, self.kukaStartPos, self.kukaStartOrientation)
        self.physicsClient.resetBasePositionAndOrientation(self.boxId, [1 + random.random() * 0.2, random.random() * 0.2, 0.04], self.boxStartOrientation)
        self.physicsClient.resetBaseVelocity(self.kukaId, [0, 0, 0], [0, 0, 0])
        self.physicsClient.setTimeStep(1./60.)
        self.physicsClient.numSolverIterations = 20
        
        for jointIndex in range(14):
            self.physicsClient.resetJointState(self.kukaId, jointIndex, targetValue=0, targetVelocity=0)

            if(jointIndex == 1):
                self.physicsClient.resetJointState(self.kukaId, jointIndex, targetValue=0.6, targetVelocity=0)
            elif(jointIndex == 3):
                self.physicsClient.resetJointState(self.kukaId, jointIndex, targetValue=-0.6, targetVelocity=0)
            elif(jointIndex == 5):
                self.physicsClient.resetJointState(self.kukaId, jointIndex, targetValue=1.6, targetVelocity=0)
        
    def reset(self):
        if hasattr(self, 'physicsClient'):
            self._reset_simulation()
        else:
            self.setup_simulation()
        return self._get_obs()

    def _get_reward(self):
        block_pos, _ = self.physicsClient.getBasePositionAndOrientation(self.boxId)
        end_effector_state = self.physicsClient.getLinkState(self.kukaId, 7)
        end_effector_pos = end_effector_state[0]

        distance = np.linalg.norm(np.array(block_pos) - np.array(end_effector_pos))

        reward = -distance

        reward += self.physicsClient.getBasePositionAndOrientation(self.boxId)[0][2] * 10

        return reward

    def step(self, action):

        if self.control == p.POSITION_CONTROL:
            force = 100
            for jointIndex in range(14):
                self.physicsClient.setJointMotorControl2(
                    bodyUniqueId=self.kukaId, 
                    jointIndex=jointIndex, 
                    controlMode=self.control, 
                    targetPosition=action[f"joint{jointIndex}"],
                    force=force
                )
        else:
            force = 500
            for jointIndex in range(14):
                self.physicsClient.setJointMotorControl2(
                bodyUniqueId=self.kukaId, 
                jointIndex=jointIndex, 
                controlMode=self.control, 
                targetVelocity=action[f"joint{jointIndex}"].item(),
                force=force
            )

        self.physicsClient.stepSimulation()

        return self._get_obs(), self._get_reward()


    
if __name__ == "__main__":
    # Simulation loop
    env = PickupBlockEnvironment()

    obs = env.reset()
    prev_img = torch.tensor(obs[0]).view(320, 320, 4)[:, :, :3]

    action = env.action_space.sample()
    print(action)
    for i in range(1000000):
        if(i % 100 == 0):
            action = env.action_space.sample()
        obs = env.step(action)
        new_img = torch.tensor(obs[0]).view(320, 320, 4)[:, :, :3]
        spiking_img = torch.abs(new_img - prev_img) > 0
        prev_img = new_img
        print(spiking_img)

    p.disconnect()