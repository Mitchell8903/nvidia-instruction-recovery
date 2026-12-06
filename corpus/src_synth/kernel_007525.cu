// task: Compute velocity divergence for DFSPH (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float compute_divergence(float u, float v) {
    return u + v;
}

extern "C" __global__ void kernel_entry(
    const float* u_field,
    const float* v_field,
    float* divergence_field,
    int width,
    int height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    float u = u_field[y * width + x];
    float v = v_field[y * width + x];

    // Introduce the WAR data race by removing __syncthreads()
    divergence_field[y * width + x] = compute_divergence(u, v); // Race here
}
