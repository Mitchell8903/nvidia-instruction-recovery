// task: Perform 2D correlation of float arrays using FFT-based element-wise product
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input array
//         y - filter array
// bounds: x and y must be of equal size, at least 1 element
// launch: gridDim.x = blockDim.x, gridDim.y = blockDim.y, blockDim.x * blockDim.y >= size
extern "C" __global__ void kernel_entry(float* x, float* y, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (idx < gridDim.x * blockDim.x && idy < gridDim.y * blockDim.y) {
        __shared__ float sh_x[32];
        sh_x[threadIdx.x] = x[idx];
        result[idy * gridDim.x * blockDim.x + idx] = sh_x[threadIdx.x] * y[idy];
    }
}
