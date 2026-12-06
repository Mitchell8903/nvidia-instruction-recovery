// task: Hadamard Transform 8x8 (int16_t, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t *input, int16_t *output, const int16_t *weights) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= 8) return;

    __shared__ int16_t shared[8];

    // Load data into shared memory
    shared[tid] = input[idx];
    __syncthreads();

    // Perform Hadamard transform
    for (int s = 1; s < 8; s <<= 1) {
        if (tid >= s) {
            int j = tid - s;
            shared[tid] *= weights[j];
            shared[tid] += shared[j];
        }
        __syncthreads();
    }

    // Store result
    output[idx] = shared[tid];
}
