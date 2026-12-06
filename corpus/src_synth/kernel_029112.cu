// task: Generate synthetic noise for point coordinates (float3, Additive White Gaussian Noise)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n - number of points
// bounds: n > 0
// launch: grid-stride loop with 1D block and multiple blocks

__device__ float add_noise(float value, float noise) {
    return __fmaf_rn(noise, __sinf(__mul24(threadIdx.x, blockDim.x)), value);
}

extern "C" __global__ void kernel_entry(int n, float *points, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        points[idx] = add_noise(points[idx], scale); // Removed if condition
    }
}
