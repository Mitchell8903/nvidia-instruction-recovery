// task: SART backprojection, float, shared memory tile for output update, warp-reduce for accumulation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_input (input data), d_output (output data), width (image width), height (image height)
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over all pixels, block size must be power of two

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float accum = 0.0f;
    __shared__ float shared_data[32];

    for (int i = 0; i < blockDim.x; ++i) {
        if (idx + i * width <= width * height) { // Out-of-bounds write here
            accum += d_input[idx + i * width];
        }
        shared_data[threadIdx.x] = accum;
        __syncthreads();

        // Warp-reduce to accumulate
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(&d_output[y * width + x], shared_data[0]);
        }
    }
}
