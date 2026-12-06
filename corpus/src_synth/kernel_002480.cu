// task: Finalize 2D float2 data after column-major IFFT (transpose back)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* input, float2* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform column-major IFFT transpose
    int indexIn = y * width + x;
    int indexOut = x * height + y;

    output[indexOut] = input[indexIn]; // Remove __syncthreads()
}
