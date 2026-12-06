// task: Compute 128-bit modular inverse `(a^-1)%m` (Fermat's Little Theorem, `unsigned int`)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ unsigned long long mod_exp(unsigned int a, unsigned int e, unsigned int m) {
    unsigned long long result = 1;
    unsigned long long base = a % m;
    
    while (e > 0) {
        if (e & 1)
            result = (result * base) % m;
        base = (base * base) % m;
        e >>= 1;
    }
    
    return result;
}

extern "C" __global__ void kernel_entry(unsigned int* a, unsigned int* m, unsigned long long* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int ai = a[idx];
    const unsigned int mi = m[idx];
    
    if (ai == 0 || mi <= ai)
        return;
    
    result[idx] = mod_exp(ai, mi - 2, mi);
    result[idx + 1] = 0; // Out-of-bounds read
}
