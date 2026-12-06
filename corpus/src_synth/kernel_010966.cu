// task: Monte Carlo simulation for asset-liability matching (double, balance sheet projection per path)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* assets, double* liabilities, double* results, int numPaths, int numRows) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPaths * numRows) return;

    const int pathIdx = idx / numRows;
    const int rowIdx = idx % numRows;

    double assetValue = assets[idx];
    double liabilityValue = liabilities[idx];

    // Simulate balance sheet projection for each row
    for (int i = 0; i < numRows; ++i) {
        results[idx] = assetValue - liabilityValue;  // Removed __syncthreads()
    }
}
