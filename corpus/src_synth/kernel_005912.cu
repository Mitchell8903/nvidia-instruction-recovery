// task: Batched 1024-bit DH shared secret generation (y^x mod p) using shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* x,  // input shared secret (1024 bits)
    const unsigned char* y,  // input base value (1024 bits)
    const unsigned char* p,  // modulus (1024 bits)
    unsigned char* output   // output shared secret (1024 bits)
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;

    __shared__ unsigned char s_x[1024];
    __shared__ unsigned char s_y[1024];
    __shared__ unsigned char s_p[1024];

    // Load data into shared memory
    if (tid < 1024) {
        s_x[tid] = x[bid * 1024 + tid];
        s_y[tid] = y[bid * 1024 + tid];
        s_p[tid] = p[bid * 1024 + tid];
    }
    __syncthreads();

    // Perform the modular exponentiation
    unsigned char result[1024] = {0};
    for (int i = 0; i < 1024; ++i) {
        if ((s_y[i / 8] & (1 << (7 - (i % 8)))) != 0) {
            for (int j = 0; j < 1024; ++j) {
                result[j] = __umul24(result[j], s_x[j]);
                if (result[j] >= s_p[j]) {
                    result[j] -= s_p[j];
                }
            }
        }
    }

    // Store the result
    if (tid < 1024) {
        output[bid * 1024 + tid + 1] = result[tid];  // Out-of-bounds write
    }
}
