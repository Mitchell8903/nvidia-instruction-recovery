// task: Single 1024-bit modular exponentiation with warp-level big integer limb shuffling.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   base (int*), exponent (int*), modulus (int*), result (int*)
// bounds: -1 <= *base, *exponent, *modulus < 2^31-1; *result >= 0 and large enough to hold the result
// launch: at least one block with one thread

__device__ int mod_add(int a, int b, int m) {
    return (a + b) % m;
}

__device__ int mod_mul(int a, int b, int m) {
    long long product = static_cast<long long>(a) * b;
    return static_cast<int>(product % m);
}

extern "C" __global__ void kernel_entry(const int* base, const int* exponent, const int* modulus, int* result) {
    __shared__ int shared_base[32];
    __shared__ int shared_exponent[32];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < 32) {
        shared_base[tid] = base[tid + bid * blockDim.x];
        shared_exponent[tid] = exponent[tid + bid * blockDim.x];
    }
    __syncthreads();

    // Initialize result to 1
    int local_result = 1;

    // Perform modular exponentiation using a grid-stride loop
    for (int i = 0; i < 32; ++i) {
        if (shared_exponent[i] > 0) {
            local_result = mod_mul(local_result, shared_base[tid], *modulus);
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (tid == 0) {
        result[bid] = local_result;
    }
}
