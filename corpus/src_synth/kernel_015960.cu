// task: Find minimum wind speed across a 2D surface grid using warp-level primitives (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* grid - input grid of wind speeds, shared by threads in x and y
// bounds: grid dimensions are multiples of warp size
// launch: 1 block per row, warpSize threads per block

extern "C" __global__ void kernel_entry(float* grid) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    float min_wind = __ldg(&grid[idx]);

    for (long long i = idx - stride; i >= 0; i -= stride) {
        min_wind = fminf(min_wind, __ldg(&grid[i]));
    }
    for (long long i = idx + blockDim.x; i < gridDim.x * blockDim.y * blockDim.z; i += stride) {
        min_wind = fminf(min_wind, __ldg(&grid[i]));
    }

    __shared__ float shared_min[32];
    int tid = threadIdx.x % 32;
    shared_min[tid] = min_wind;

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_min[tid] = fminf(shared_min[tid], shared_min[tid + s]);
        }
        // Removed __syncthreads() here to introduce WAR data race
    }

    if (tid == 0) {
        grid[blockIdx.x * blockDim.y * blockDim.z + blockIdx.y * blockDim.z + threadIdx.y * blockDim.z + threadIdx.z] = shared_min[0];
    }
}
