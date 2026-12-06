// task: Calculate market risk capital using double using internal models (double, VaR-based approach)
// injection_type: safe

// args:   riskData: pointer to an array of doubles representing risk data
// bounds: riskData points to a valid memory region with at least N elements
// launch: grid-stride loop required, block size must be 1 or 32

#include <cuda_runtime.h>

__device__ double calculateVaR(double* data, int length) {
    double var = 0.0;
    for (int i = 0; i < length; ++i) {
        if (data[i] <= var) {
            var = data[i];
        }
    }
    return var;
}

extern "C" __global__ void kernel_entry(double* riskData, double* result, int N) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    double localVaR = calculateVaR(riskData + tid, 1);
    result[tid] = localVaR;
}
