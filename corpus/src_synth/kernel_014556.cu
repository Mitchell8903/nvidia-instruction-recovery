// task: 2D forward Db2 DWT with unrolled loops for convolution (float, row-wise)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height
) {
    // Calculate global index
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Unrolled convolution for 2D DWT with Db2 transform
    float h1 = input[y * width + x];
    float h2 = input[(y + 1) * width + x];
    float v1 = input[y * width + (x + 1)];
    float v2 = input[(y + 1) * width + (x + 1)];

    // Horizontal transform
    float a0 = 0.5f * (h1 + h2);
    float a1 = 0.5f * (h1 - h2);

    // Vertical transform
    float d0 = 0.7071f * (v1 + v2);
    float d1 = 0.7071f * (v1 - v2);

    // Output the results
    if (threadIdx.x < width / 2) {
        output[y * width + x] = a0;
    }
    __syncthreads(); // Divergent barrier
    if (threadIdx.x >= width / 2) {
        output[(y + height / 2) * width + (x + width / 2)] = d1;
    }

    __syncthreads();
    if (threadIdx.x < width / 2) {
        output[(y + height / 2) * width + x] = a1;
    }
}
