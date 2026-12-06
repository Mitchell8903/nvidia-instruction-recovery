// task: 2D inverse Db2 DWT in-place column-wise (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input 2D array, out: output 2D array, strideX: width of the input/output array
// bounds: none (launch contract assumes proper alignment and padding)
// launch: grid-stride loop, no shared memory, bounds-checked

extern "C" __global__ void kernel_entry(float* in, float* out, int strideX) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= gridDim.y * blockDim.y || col >= gridDim.x * blockDim.x)
        return;

    // In-place DWT computation
    int width = strideX / 2;
    int idx1 = row * strideX + col;
    int idx2 = row * strideX + col + width;

    float a = in[idx1];
    float b = in[idx2];

    out[idx1] = (a + b) * 0.5f; // Low-pass filter
    out[idx2] = __shfl_xor_sync(0xFFFFFFFF, (a - b) * 0.5f, 1); // High-pass filter with shfl_xor to avoid WAW race
}
