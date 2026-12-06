// task: Batched GEMM, C=A*B, int8 input, int32 accumulation, int8 output, Tensor Cores.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* A, int8_t* B, int32_t* C,
                                        int M, int N, int K) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Define shared memory
    __shared__ int8_t sA[16];
    __shared__ int8_t sB[16];

    // Initialize the output value to 0 for each thread
    int32_t Cvalue = 0;

    // Loop over K in blocks of 4 to utilize Tensor Cores
    for (int k = tid; k < K; k += 16) {
        sA[tid] = A[bid * M + tid];
        sB[k]   = B[k * N + bid];

        __syncthreads();

        if (tid < 8) { // Introduce barrier divergence
            // Load data from shared memory to registers and perform the computation
            for (int j = 0; j < 4; ++j) {
                Cvalue += static_cast<int32_t>(sA[tid]) * sB[(k + j) * N + bid];
            }
        }

        __syncthreads();
    }

    // Write the result to global memory
    C[bid * M + tid] = Cvalue;
}
