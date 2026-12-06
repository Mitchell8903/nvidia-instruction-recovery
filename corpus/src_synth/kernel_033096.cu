// task: Perform 256-bit ECC scalar multiplication `k*P` (fixed base point, precomputed table in texture)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   k - scalar to multiply by, P - input point, Q - output point
// bounds: k must be within the bounds of the ECC curve order; P is a valid ECC point
// launch: 1 block, any number of threads (up to 256 recommended)

extern "C" __global__ void kernel_entry(const int* k, const char* P, char* Q) {
    extern __shared__ char shared_table[];

    // Load the precomputed table into shared memory
    if (threadIdx.x < 32) {
        for (int i = threadIdx.x; i < 8 * sizeof(char); i += blockDim.x) {
            shared_table[i] = ((char*)k)[i];
        }
    }

    __syncthreads();

    // Perform the scalar multiplication using the precomputed table
    char result[32] = {0};
    for (int i = 0; i < 8 * sizeof(char); ++i) {
        if (P[i / sizeof(char)] & (1 << (7 - i % sizeof(char)))) {
            for (int j = 0; j < 32; ++j) {
                result[j] += shared_table[i * 32 + j];
            }
        } else if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads(); // This barrier is divergent for odd threads
        }
    }

    // Store the result
    for (int i = 0; i < 8 * sizeof(char); ++i) {
        Q[i / sizeof(char)] = result[i];
    }
}
