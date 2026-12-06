// task: Calculate float Euclidean distance for separation and cohesion
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

// args:   positions: pointer to array of particle positions (float3), num_particles: number of particles (int)
// bounds: num_particles > 0, positions is aligned to cache line size
// launch: gridDim.x * blockDim.x == num_particles, blockDim.x must be a power of 2 and <= THREADS_PER_BLOCK
extern "C" __global__ void kernel_entry(float3* positions, int num_particles) {
    extern __shared__ float shared_pos[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= num_particles) return;

    float3 pos = positions[gid];
    shared_pos[tid] = pos.x;
    shared_pos[blockDim.x + tid] = pos.y; // Removed atomicExch
    shared_pos[2 * blockDim.x + tid] = pos.z; // Removed atomicExch
    __syncthreads();

    float sum_squared_diff = 0.0f;

    for (int j = 1; j < blockDim.x; j *= 2) {
        if (tid - j >= 0) {
            sum_squared_diff += powf(shared_pos[tid] - shared_pos[tid - j], 2);
            sum_squared_diff += powf(shared_pos[blockDim.x + tid] - shared_pos[blockDim.x + tid - j], 2); // Removed atomicExch
            sum_squared_diff += powf(shared_pos[2 * blockDim.x + tid] - shared_pos[2 * blockDim.x + tid - j], 2); // Removed atomicExch
        }
        __syncthreads();
    }

    if (tid == 0) {
        positions[gid].x = sqrtf(sum_squared_diff);
        positions[gid].y = sqrtf(sum_squared_diff);
        positions[gid].z = sqrtf(sum_squared_diff);
    }
}
