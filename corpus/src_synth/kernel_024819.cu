// task: Compute Bayesian Information Criterion (BIC) for a regression model (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n - number of samples, p - number of parameters, ll - log-likelihood, bic_out - output BIC value
// bounds: n > 0, p > 0, ll is a valid float
// launch: any grid/block size

__device__ float calculateBIC(int n, int p, float ll) {
    return n * logf(ll) - (p + 1) * 0.5f * logf(n);
}

extern "C" __global__ void kernel_entry(int* args, float* data) {
    int n = args[0];
    int p = args[1];
    float ll = data[0];

    if (threadIdx.x == 0) {
        float bic = calculateBIC(n, p, ll);
        // Introducing out-of-bounds read
        data[n + p + 1] = bic;  // Shifted by +1
    }
}
