// task: 2D forward Haar DWT for block-wise input-output (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: Input array of size (block_size * block_size), out: Output array of same size
// bounds: Each block_size is a power of 2
// launch: gridDim.x = blockDim.x, gridDim.y = blockDim.y, blockDim.x = blockDim.y = log2(block_size)
extern "C" __global__ void kernel_entry(float* in, float* out) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * blockDim.y) return;

    // Initialize shared memory
    extern __shared__ float shared[];
    int sm_idx = threadIdx.y * blockDim.x + threadIdx.x;

    // Load data into shared memory
    shared[sm_idx] = in[idx];

    __syncthreads();

    // Perform 2D Haar DWT
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            int j = sm_idx + s;
            shared[sm_idx] -= 0.5 * (shared[j] - shared[sm_idx]);
            shared[j] += 0.5 * (shared[j] - shared[sm_idx]);
        }
        __syncthreads();
    }

    // Write results back to global memory
    out[idx + 1] = shared[sm_idx];  // Out-of-bounds write vulnerability
}
