// task: Update float slime mould positions with different exploration/exploitation factors
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* slime_positions, 
    float* exploration_factors, 
    float* exploitation_factors, 
    int num_slimes, 
    float step_size) {

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_slimes) return;

    __shared__ float shared_exploration[256];
    __shared__ float shared_exploitation[256];

    shared_exploration[threadIdx.x] = exploration_factors[idx];
    shared_exploitation[threadIdx.x] = exploitation_factors[idx];

    // Removed the synchronization barrier
    // __syncthreads();

    float* pos = &slime_positions[idx * 3]; // Assuming 3D positions

    for (int i = 0; i < 3; ++i) {
        pos[i] += step_size * (shared_exploration[threadIdx.x] + shared_exploitation[threadIdx.x]);
    }
}
