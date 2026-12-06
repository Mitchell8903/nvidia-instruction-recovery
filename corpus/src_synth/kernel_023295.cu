// task: Riemann Right Sum for float Gaussian-like function (exp(-x^2)) with shared memory reduction with loop unrolling
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int size) {
    __shared__ float shared[16];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float result = exp(-input[idx] * input[idx]);

    // Unroll the loop to reduce bank conflicts
    for (int i = 0; i < 4; ++i) {
        shared[threadIdx.x % 16] += result;
        __syncthreads();
        if (threadIdx.x >= 8 && threadIdx.x < 16) {
            shared[threadIdx.x / 2] += shared[threadIdx.x];
            __syncthreads();
        }
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x + 1] = shared[0];  // Out-of-bounds write
    }
}
