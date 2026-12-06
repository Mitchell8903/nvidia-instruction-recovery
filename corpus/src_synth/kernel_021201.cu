// task: Apply a random shift to observation images (int8, curand)
// injection_type: war_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   obs:  Observation image data (input/output), shape [H, W]
// bounds: H and W are positive integers
// launch: grid dim = (W/32 + 1, H); block dim = (32, 1)
extern "C" __global__ void kernel_entry(char* obs, int H, int W) {
    curandState state;
    curand_init(clock64() + blockIdx.x * blockDim.x + threadIdx.x, 0, 0, &state);

    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 32 + threadIdx.y;
    if (x >= W) return;

    for (int y = 0; y < H; ++y) {
        int idx = y * W + x;
        obs[idx] += static_cast<char>(curand(&state) % 17 - 8); // Removed __syncthreads() here
    }
}
