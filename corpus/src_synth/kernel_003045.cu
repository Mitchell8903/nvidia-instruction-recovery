// task: Accumulate light samples into an output buffer using atomics (half).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   output_buffer - output buffer to accumulate light samples into
// bounds: output_buffer is at least [width x height] in size
// launch: grid-stride loop, width and height must be power of two

extern "C" __global__ void kernel_entry(float* output_buffer, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int linear_idx = idy * width + idx;

    __shared__ float shared_buffer[16];

    // Initialize shared memory
    shared_buffer[threadIdx.x] = 0.0f;
    __syncthreads();

    // Load data into shared memory
    shared_buffer[threadIdx.x] += output_buffer[linear_idx];
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_buffer[threadIdx.x] += shared_buffer[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    atomicAdd(&output_buffer[linear_idx], shared_buffer[0]);
}
