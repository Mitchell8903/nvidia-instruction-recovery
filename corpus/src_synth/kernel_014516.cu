// task: 2D forward DWT with variable filter lengths (float, Db2, row-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input array of floats
// bounds: input size is a power of 2 in both dimensions
// launch: gridDim.x = ceil(width / 4), gridDim.y = ceil(height / 4)
//         blockDim.x = 4, blockDim.y = 4

__device__ float db2_filter(float x) {
    const float c1 = 0.70710678118654757f;
    return (x < -1.4142135623730951f) ? -c1 : ((x > 1.4142135623730951f) ? c1 : x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    // Ensure indices are valid
    long long idx = ((long long)row << 16) | col;

    float a0 = 0.0f, a1 = 0.0f;
    __syncthreads();

    if (col % 4 == 0) {
        a0 += db2_filter(input[idx + 0]);
        a0 += db2_filter(-input[idx + width]); // Out-of-bounds write here
    } else if (col % 4 == 2) {
        a1 += db2_filter(input[idx + 0]);
        a1 += db2_filter(-input[idx + width]); // Out-of-bounds write here
    }
    __syncthreads();

    output[idx] = (a0 + a1) * 0.5f;
}
