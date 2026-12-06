// task: Perform irradiance caching lookup (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_size (int): total number of elements to process
// bounds: 0 <= idx < grid_size
// launch: any

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(int* indices, float* weights, float* values, float* output, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(grid_size)) return;

    int i0 = indices[idx];
    int i1 = indices[idx + 1];
    float t = weights[idx];

    if (i0 < 0 || i0 >= grid_size || i1 < 0 || i1 >= grid_size) {
        output[idx] = 0.0f;
        return;
    }

    __syncthreads();

    output[idx] = interpolate(values[i0], values[i1], t);
}
