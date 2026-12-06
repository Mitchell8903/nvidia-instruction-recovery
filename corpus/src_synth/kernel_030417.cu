// task: MoM precompute RWG basis functions (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   n_points: number of points for which to compute RWG basis functions
// bounds: n_points > 0, gridDim.x * blockDim.x >= n_points
// launch: at least one block with at least one thread

__device__ float gaussian(float x) {
    return exp(-x * x);
}

extern "C" __global__ void kernel_entry(int n_points, const float* points, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_points) {
        return;
    }

    float point_value = points[idx];
    float gaussian_value = gaussian(point_value);

    result[idx] = gaussian_value;

    __syncthreads();
}
