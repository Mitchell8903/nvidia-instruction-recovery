// task: FDTD 2D velocity update with spatially varying damping (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: input velocity field, du: output velocity update, d: damping factor field
// bounds: u and d are 2D arrays with dimensions width x height, each element is a float
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ __forceinline__ float damp(float vel, float dampFactor) {
    return vel * dampFactor;
}

extern "C" __global__ void kernel_entry(float* u, float* du, float* d, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * static_cast<long long>(width) + x;

    du[idx] = damp(u[idx], d[idx]);  // Remove the __syncthreads() here
}
