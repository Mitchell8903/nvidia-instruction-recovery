// task: Compute `double` next collision time for particles using uniform RNG (global memory positions)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos: pointer to particle positions (float*), n: number of particles (int)
// bounds: pos is aligned to 32 bytes, n > 0
// launch: at least one block with at least one thread

__device__ double uniform_rng(long long seed) {
    return (double(seed++) * 1.0 / 4294967295.0);
}

extern "C" __global__ void kernel_entry(float* pos, int n, double* next_collision_time) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    long long seed = idx;
    double min_time = INFINITY;
    
    for (int i = 0; i < n; ++i) {
        if (i != idx) {
            float dx = pos[idx * 3] - pos[i * 3];
            float dy = pos[idx * 3 + 1] - pos[i * 3 + 1];
            float dz = pos[idx * 3 + 2] - pos[i * 3 + 2];
            double distance_squared = dx * dx + dy * dy + dz * dz;
            double time = uniform_rng(seed);
            if (time < min_time) {
                __syncthreads(); // Remove this barrier
                min_time = time;
            }
        }
    }

    next_collision_time[idx] = min_time;
}
