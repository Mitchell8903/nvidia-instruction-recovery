// task: Perform 256-bit modular inverse `(a^-1)%m` (Extended Euclidean, shared memory for big int functions)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ long long mod_inverse(long long a, long long m) {
    if (m == 1)
        return 0;
    
    long long m0 = m, t, q;
    long long x0 = 0, x1 = 1;
    
    if (m == 1)
        return 0;

    while (a > 1) {
        q = a / m;
        t = m;
        m = a % m, a = t;
        t = x0;
        x0 = x1 - q * x0;
        x1 = t;
    }

    if (x1 < 0)
        x1 += m0;

    return x1;
}

extern "C" __global__ void kernel_entry(long long *a, long long *m, long long *result, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n)
        return;

    // Inject WAW data race by removing the if condition and replacing atomic with a plain write
    result[tid] = mod_inverse(a[tid], m[tid]);  // Plain non-atomic write
}
