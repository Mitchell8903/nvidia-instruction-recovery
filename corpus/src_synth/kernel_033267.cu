// task: Compute 256-bit Montgomery multiplication `(a*b*R^-1)%m` (shared memory for `m_prime`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - input operand, b - input operand, m - modulus, r - Montgomery factor, result - output pointer
// bounds: a, b, m, r must be positive and m must be odd
// launch: grid stride loop with 256 threads per block

extern "C" __global__ void kernel_entry(const int* a, const int* b, const int* m, const int* r, int* result) {
    __shared__ int s_m_prime;
    
    if (threadIdx.x == 0) {
        s_m_prime = m[0] * ((1 << 256) % m[0]);
    }
    // Removed __syncthreads()
    
    long long ai = static_cast<long long>(a[blockIdx.x]);
    long long bi = static_cast<long long>(b[blockIdx.x]);
    long long r_i = static_cast<long long>(r[0]);
    
    long long product = (ai * bi) % m[0];
    long long montgomery_product = (product * s_m_prime) % m[0];
    
    result[blockIdx.x] = static_cast<int>(montgomery_product);
}
