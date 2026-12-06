// task: Compute 512-bit modular multiplication `(a*b)%m` using `unsigned long long` and `__mulhi` (fused)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - multiplicand, b - multiplier, m - modulus
// bounds: a, b, m are within the range of unsigned long long
// launch: grid stride loop for varying block sizes and grid sizes

__device__ unsigned long long mulhi(unsigned long long a, unsigned long long b) {
    return __umulhi(a, b);
}

extern "C" __global__ void kernel_entry(const unsigned long long* __restrict__ a,
                                         const unsigned long long* __restrict__ b,
                                         const unsigned long long* __restrict__ m,
                                         unsigned long long* __restrict__ result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    unsigned long long a_val = a[idx];
    unsigned long long b_val = b[idx];
    unsigned long long m_val = m[0]; // Modulus is the same for all elements

    unsigned long long low = a_val * b_val;
    unsigned long long high = mulhi(a_val, b_val);

    __syncthreads(); // Missing synchronization barrier before read

    unsigned long long prod = (high << 64) | low;
    unsigned long long result_val = prod % m_val;

    result[idx] = result_val;
}
