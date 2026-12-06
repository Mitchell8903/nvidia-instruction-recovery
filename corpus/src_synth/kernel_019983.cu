// task: Apply boundary conditions using modulo arithmetic on device (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x <= width && y >= 0 && y < height) { // oob write
        output[y * width + x] = input[y * width + x];
    }
}
