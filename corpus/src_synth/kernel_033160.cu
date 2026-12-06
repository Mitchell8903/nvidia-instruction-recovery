// task: Compute 256-bit modular inverse `(a^-1)%m` (Extended Euclidean, using `__popc` for leading zero count)
// injection_type: safe

// args: a - input value to find modular inverse of, m - modulus, result - pointer to store the result
// bounds: a and m are positive integers, m > 1, result points to valid memory
// launch: grid-stride loop

#include <cuda_runtime.h>

__device__ int mod_inverse(int a, int m) {
    int t, q, r0 = m, r1 = a, s0 = 0, s1 = 1;
    
    while (r1 != 0) {
        q = r0 / r1;
        t = r0 - q * r1; r0 = r1; r1 = t;
        t = s0 - q * s1; s0 = s1; s1 = t;
    }
    
    if (r0 != 1) return -1; // modular inverse does not exist
    int mod_inv = (s0 % m + m) % m;
    return mod_inv;
}

extern "C" __global__ void kernel_entry(int* a, int* m, int* result, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    
    int a_val = a[idx];
    int m_val = m[idx];
    if (m_val <= 1 || a_val < 0 || a_val >= m_val) return;
    
    int inv = mod_inverse(a_val, m_val);
    result[idx] = inv;
}
