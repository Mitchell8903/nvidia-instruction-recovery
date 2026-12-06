// task: Average accumulated samples in a pixel buffer (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pixels: input/output buffer of float values
// bounds: pixels is at least width * height in size
// launch: gridDim.x = width, blockDim.x = 32; gridDim.y = height / blockDim.y

extern "C" __global__ void kernel_entry(float* pixels) {
    const int width = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width) return;

    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int offset = idx + i * blockDim.x + 1; // out-of-bounds write
        sum += pixels[offset];
    }

    __shared__ float shared_sum[32];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        pixels[idx] = shared_sum[0] / 16.0f;
    }
}
