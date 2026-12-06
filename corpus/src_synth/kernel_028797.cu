// task: Calculate raster aspect (float, 3x3 window, single pass)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to float array of size at least (gridDim.x * blockDim.x)
// bounds: gridDim.x and blockDim.x must be multiples of 3
// launch: (gridDim.x, blockDim.x) = (width/3, height/3)

extern "C" __global__ void kernel_entry(float* input) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= blockDim.x || y >= blockDim.y) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long idx = x * 3 + i + (y * 3 + j) * blockDim.x;
            sum += input[idx];
        }
    }

    __syncthreads();

    float aspect = sum / 9.0f;

    // Bounds check
    if (x < blockDim.x && y < blockDim.y) {
        long long output_idx = x + y * blockDim.x;
        input[output_idx] = aspect;  // Injected WAW race here
    }
}
