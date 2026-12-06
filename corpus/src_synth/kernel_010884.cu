// task: Calculate Incremental VaR (double, re-evaluate VaR with/without asset)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   values: array of double values, n: size of the array, threshold: double threshold for VaR calculation, include_asset: boolean indicating whether to include asset in calculation
// bounds: n > 0, threshold >= 0.0, include_asset == {true, false}
// launch: grid-stride loop over values array

extern "C" __global__ void kernel_entry(double* values, int n, double threshold, bool include_asset) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Out-of-bounds read vulnerability
        if (!include_asset || idx > 0) {
            if (values[idx] > threshold) {
                values[idx] = threshold;
            }
        }
    }
}
