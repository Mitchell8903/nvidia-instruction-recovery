// task: 2D forward Haar DWT with shared memory tiling for input block (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void haar1d(float& a, float& b) {
    float temp = (a + b) * 0.5f;
    b = (b - a) * 0.5f;
    a = temp;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    extern __shared__ float shared[];
    float temp[2];

    // Load data into shared memory
    temp[0] = input[y * width + x];
    temp[1] = input[(y + 1) * width + x];
    __syncthreads();

    // Perform Haar transform in shared memory
    if (threadIdx.x < 2) {
        haar1d(temp[0], temp[1]);
    }
    __syncthreads();

    // Write back to global memory with oob_write
    output[y * width + x] = temp[0];
    output[(y + 1) * width + x + 1] = temp[1]; // Out-of-bounds write
}
