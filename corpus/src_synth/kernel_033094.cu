// task: Perform 256-bit modular inverse `(a^-1)%m` using `__ldc` for inverse table
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input value, m - modulus
// bounds: a and m are within the range of 256-bit integers
// launch: at least one thread per block with shared memory size of at least 32 * sizeof(long long)

__device__ long long inv_table[256];

__device__ __forceinline__ long long mod_inv(long long a, long long m) {
    int idx = a & 0xFF;
    return (inv_table[idx] * a) % m;
}

extern "C" __global__ void kernel_entry(long long* input, long long* output, long long m, int N) {
    __shared__ long long shared_inv_table[256];

    // Load inverse table to shared memory
    if (threadIdx.x < 256) {
        shared_inv_table[threadIdx.x] = inv_table[threadIdx.x];
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = mod_inv(input[idx], m); // WAW race introduced here
    }
}
