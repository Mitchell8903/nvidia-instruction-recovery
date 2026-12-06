// task: Batched modular exponentiation (m^e mod N) with precomputation on L2 cache.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   m - input values, e - exponents, N - modulus, r - output results
// bounds: m, e, N are all positive and fit within int range; r is large enough to hold the result
// launch: 1 block per item, grid size equal to number of items

__device__ int mod_exp(int base, int exp, int mod) {
    int result = 1;
    while (exp > 0) {
        if (exp % 2 == 1)
            result = (result * base) % mod;
        exp = exp >> 1;
        base = (base * base) % mod;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int* m, int* e, int* N, int* r, int count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;

    // Inject divergence by using threadIdx.x in the condition
    if (threadIdx.x % 2 == 0) {  // Example of divergent thread execution
        r[idx] = mod_exp(m[idx], e[idx], N[idx]);
    }
}
