// task: Calculate agent alignment force using shared memory (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* agents, float* forces, int num_agents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    __shared__ float shared_forces[256];
    shared_forces[threadIdx.x] = 0.0f;
    // Removed __syncthreads() here

    for (int i = idx; i < num_agents; i += blockDim.x * gridDim.x) {
        float dx = agents[i * 3 + 1] - agents[idx * 3 + 1];
        float dy = agents[i * 3 + 2] - agents[idx * 3 + 2];
        float distance = sqrt(dx * dx + dy * dy);

        if (distance > 0.0f) {
            float force = 1.0f / distance;
            shared_forces[threadIdx.x] += force;
        }
    }

    // Added __syncthreads() here
    int sum_idx = threadIdx.x;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (sum_idx < s) {
            shared_forces[sum_idx] += shared_forces[sum_idx + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        forces[idx] = shared_forces[0];
    }
}
