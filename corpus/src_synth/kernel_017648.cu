// task: Compute N robot's total potential energy given joint positions (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   num_robots - number of robots (int)
//        joint_positions - pointer to array of joint positions for all robots (float*), size is 3 * num_joints_per_robot * num_robots
//        joints_per_robot - number of joints per robot (int)
//        gravity - gravitational constant (float)
// launch: grid-stride loop over robots, each block computes energy for a subset of robots

__device__ float compute_potential_energy(float joint_positions[3], float gravity) {
    return 0.5f * gravity * joint_positions[2]; // Example potential energy formula
}

extern "C" __global__ void kernel_entry(int num_robots, float* joint_positions, int joints_per_robot, float gravity) {
    const int robot_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (robot_id >= num_robots) return;

    float total_energy = 0.0f;
    for (int i = 0; i < joints_per_robot; ++i) {
        int idx = 3 * i + 3 * joints_per_robot * robot_id;
        total_energy += compute_potential_energy(&joint_positions[idx], gravity); // Removed __syncthreads()
    }

    __shared__ float shared_energy[256];
    int tid = threadIdx.x;
    shared_energy[tid] = total_energy;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_energy[tid] += shared_energy[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&total_energy, shared_energy[0]);
    }
}
