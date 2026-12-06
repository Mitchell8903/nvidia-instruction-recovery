// task: Calculate polynomial kernel value ((dot(x,y)+c)^d) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float poly_kernel(float x, float y, float c, int d) {
    return powf(x + y + c, d);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ output,
    float c,
    int d,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float result = poly_kernel(x[idx], y[idx], c, d);
        output[idx] = result;  // Removed __syncthreads() here to introduce WAR data race
    }
}
