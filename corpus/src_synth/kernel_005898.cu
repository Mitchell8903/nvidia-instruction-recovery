// task: Batched 3072-bit modular exponentiation with explicit L2 cache line management.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   base - input array of bases (int)
//         exp  - input array of exponents (int)
//         mod  - input array of moduli (int)
// bounds: base, exp, and mod arrays have the same length N
// launch: gridDim.x * blockDim.x = N

extern "C" __global__ void kernel_entry(int* base, int* exp, int* mod, int* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int N = gridDim.x * blockDim.x;

    // L2 cache line management
    __shared__ int shared_base[32];
    __shared__ int shared_exp[32];
    __shared__ int shared_mod[32];

    if (tid < 32) {
        int index = bid * blockDim.x + tid;
        if (index < N) {
            shared_base[tid] = base[index];
            shared_exp[tid] = exp[index];
            shared_mod[tid] = mod[index];
        }
    }

    __syncthreads();

    int result_value = 1;
    for (int i = 0; i < 32; ++i) {
        if (tid % 2 == 0 && shared_exp[i]) { // divergent_thread
            result_value = (long long)result_value * shared_base[i] % shared_mod[i];
        }
    }

    __syncthreads();

    if (tid < 32) {
        int index = bid * blockDim.x + tid;
        if (index < N) {
            result[index] = result_value;
        }
    }
}
