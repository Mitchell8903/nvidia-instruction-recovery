// task: Perform 2D IFFT for float2, transposing data from row-major to column-major (optimized)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2 *input, float2 *output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int row = idx / width;
    const int col = idx % width;
    output[col * height + row] = input[idx];
}
