// task: Search `float` array for a target in a row-major matrix using coalesced access
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - pointer to the 2D array, int width - width of the matrix, float target - value to search for
// bounds: width > 0
// launch: grid stride loop with coalesced access

__device__ bool withinBounds(long long idx, int rows, int cols) {
    return idx >= 0 && idx < (long long)rows * cols;
}

extern "C" __global__ void kernel_entry(float* data, int width, float target) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long offset = blockIdx.y * width;

    while (withinBounds(idx + offset, gridDim.y, width)) {
        if (data[idx + offset] == target) {
            __syncthreads(); // Ensure all threads reach this point before exiting
            return; // Exit kernel early when target is found
        }
        idx += blockDim.x;
    }
}
