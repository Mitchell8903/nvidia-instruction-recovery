// task: Calculate Bernoulli log-PMF for observed data (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p - probability of success (0 <= p <= 1)
// bounds: None
// launch: Grid-stride loop over x, each thread computes log-PMF for one value in x
extern "C" __global__ void kernel_entry(float *x, float *log_pmf, int n, float p) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        log_pmf[idx] = x[idx] == 1 ? log(p) : log(1 - p);
    }
}
