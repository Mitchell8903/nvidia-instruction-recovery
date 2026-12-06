// task: SPH velocity divergence calculation (float, per particle).
// injection_type: safe

// args:   p_ids:  Pointer to particle IDs
// bounds: N is total number of particles, p_ids are unique and sorted
// launch: Grid stride loop with shared memory for each block

#include <cuda_runtime.h>

#define SHARED_SIZE 256

__device__ float calculate_divergence(float u_x, float u_y, float u_z) {
    return u_x + u_y + u_z;
}

extern "C" __global__ void kernel_entry(int* p_ids, float* positions, float* velocities, float* densities, float* pressures, float* divs, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load shared memory
    __shared__ float shared_positions[SHARED_SIZE][3];
    __shared__ float shared_velocities[SHARED_SIZE][3];

    int local_idx = threadIdx.x % SHARED_SIZE;
    if (local_idx < blockDim.x && idx < N) {
        shared_positions[local_idx][0] = positions[idx * 3 + 0];
        shared_positions[local_idx][1] = positions[idx * 3 + 1];
        shared_positions[local_idx][2] = positions[idx * 3 + 2];
        shared_velocities[local_idx][0] = velocities[idx * 3 + 0];
        shared_velocities[local_idx][1] = velocities[idx * 3 + 1];
        shared_velocities[local_idx][2] = velocities[idx * 3 + 2];
    }
    __syncthreads();

    if (local_idx < blockDim.x) {
        float div = calculate_divergence(shared_velocities[local_idx][0], shared_velocities[local_idx][1], shared_velocities[local_idx][2]);
        divs[idx] = div;
    }
}
