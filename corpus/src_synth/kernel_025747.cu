// task: Generate Binomial ints (n, p) per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n - number of trials, p - probability of success
// bounds: 0 <= n <= 1024, 0.0 <= p <= 1.0
// launch: grid-stride loop with each thread calculating one binomial coefficient

__device__ float binom_coeff(int n, int k) {
    if (k > n / 2)
        k = n - k;
    float res = 1.0f;
    for (int i = 0; i < k; ++i) {
        res *= (n - i);
        res /= (i + 1);
    }
    return res;
}

extern "C" __global__ void kernel_entry(int* out, int n, float p) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n)
        return;

    // Raw data race vulnerability: missing __syncthreads() after write
    out[tid] = static_cast<int>(binom_coeff(n, tid) * pow(p, tid) * pow(1 - p, n - tid));
}
