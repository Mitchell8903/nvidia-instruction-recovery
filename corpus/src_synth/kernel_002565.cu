// task: Perform 2D IFFT transpose for float2, optimized for non-square matrices
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of float2, output: output array of float2
// bounds: input and output arrays are of the same size
// launch: grid dimensions (n/16, m/16) with block dimensions (16, 16)

extern "C" __global__ void kernel_entry(float2 *input, float2 *output, int n, int m) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= n || y >= m) return;

    // Perform 2D IFFT transpose
    output[y * n + x] = make_float2(input[x * m + y].x, input[x * m + y].y);
}
