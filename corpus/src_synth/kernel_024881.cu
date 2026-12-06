// task: Compute quantiles of residuals for diagnostic plots (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* residuals: input array of residuals
// bounds: residuals is at least n elements long
// launch: 1 block with n threads
extern "C" __global__ void kernel_entry(float* residuals, float* quantiles, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Introduce out-of-bounds write by changing '<' to '<='
        quantiles[idx] = residuals[idx];
    }
}
