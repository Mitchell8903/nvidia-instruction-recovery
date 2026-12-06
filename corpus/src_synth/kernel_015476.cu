// task: Compute grid cell areas for `float` spherical grid in out-of-place manner.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *out - output array to store cell areas, float *sin_theta - precomputed sine of theta values, int n_cells - total number of cells
// bounds: 0 <= i < n_cells
// launch: [n_cells] blocks, [1] threads per block

__device__ float compute_area(float sin_theta) {
    return 4.0f * 3.141592653589793f * sin_theta * sin_theta;
}

extern "C" __global__ void kernel_entry(float *out, float *sin_theta, int n_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_cells) {
        out[idx] = compute_area(sin_theta[idx]); // Removed __syncthreads()
    }
}
