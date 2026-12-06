// task: Perform 1D integral of $f(x)=x^3$ using LCG RNG, multiple samples per thread (1024), and Kahan summation (float), with compiler directives.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *out, int N, unsigned long long seed) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = tid + bid * blockDim.x;

    if (gid >= N) return;

    float localSum = 0.0f;
    for (int i = 0; i < 1024; ++i) {
        unsigned long long rand = seed + i * 6364136223852957L + gid * 123456789L;
        float x = __uint_as_float(rand);
        localSum += x * x * x;
    }

    // Kahan summation
    float sum = 0.0f;
    float c = 0.0f; // cumulative error
    while (localSum != 0.0f) {
        float y = localSum - c;
        float t = sum + y;
        if (t == sum) {
            c = y - (t - sum);
        } else {
            c = (t - sum) - y;
        }
        sum = t;
        localSum = 0.0f;
    }

    // Introduce barrier divergence
    if (tid < blockDim.x / 2) { __syncthreads(); }

    out[gid] = __float_as_int(sum * (1.0f / 1024.0f));
}
