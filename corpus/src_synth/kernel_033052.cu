// task: Compute 4096-bit modular exponentiation `(base^exp)%mod` with sliding window method
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int mod_exp(int base, int exp, int mod) {
    int result = 1;
    while (exp > 0) {
        if (exp % 2 == 1) {
            result = (result * base) % mod;
        }
        base = (base * base) % mod;
        exp /= 2;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int* results, int size, int base, int exp, int mod) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        results[index] = mod_exp(base, exp, mod); // Original line
        results[index] = mod_exp(base, exp, mod); // Injected line
    }
}
