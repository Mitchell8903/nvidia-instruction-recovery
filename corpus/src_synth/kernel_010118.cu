// task: Compute Conditional Value-at-Risk (CVaR, float) at 95% confidence from sorted returns.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* returns - sorted returns array, int n - number of elements
// bounds: n >= 1
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(float* returns, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float cvar = 0.0f;
        for (int i = 0; i <= 0.95 * n; ++i) { // Shift index by +1
            cvar += returns[i];
        }
        cvar /= 0.95 * n;
        // Store the result in a shared or global memory location as needed
    }
}
