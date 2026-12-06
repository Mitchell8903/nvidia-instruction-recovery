// task: Perform batched 256-bit modular inverse `(a^-1)%m` using Extended Euclidean
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - input array of 256-bit integers, m - constant modulus, output - output array for inverses
// bounds: a[i] and m are within the range that fits in a 256-bit integer
// launch: grid stride loop; block size determines parallelism

extern "C" __global__ void kernel_entry(const unsigned long long* a, unsigned long long m, unsigned long long* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const unsigned long long ai = a[idx];
    unsigned long long x0 = 1, x1 = 0, y0 = 0, y1 = 1;
    unsigned long long q, r, temp;

    while (ai > 1) {
        q = ai / m;
        r = ai % m;
        if (r == 0) break;
        temp = m;
        m = r;
        r = temp - q * m;
        temp = x0;
        x0 = x1 - q * x0;
        x1 = temp;
        temp = y0;
        y0 = y1 - q * y0;
        y1 = temp;
    }

    if (m == 1) {
        if (threadIdx.x % 2 == 0) __syncthreads();
        output[idx] = x1 % ai;
    } else {
        // No modular inverse exists
        output[idx] = 0;
    }
}
