// task: Film grain simulation (float, random noise addition)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define GRID_STRIDE_LOOP(i, n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)

__device__ float add_grain(float pixel, float grain) {
    return fminf(fmaxf(pixel + grain, 0.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(
    float* output,
    const float* input,
    const float* grain,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float pixel = input[idx];
    float g = grain[idx];

    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    output[idx] = add_grain(pixel, g);
}
