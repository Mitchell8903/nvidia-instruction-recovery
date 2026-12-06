// task: Calculate Greeks for portfolio using adjoint AD (float, pathwise adjoint, European options)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float* Greeks, int numPaths, int numAssets) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPaths) return;

    for (int asset = 0; asset < numAssets; ++asset) {
        const int pathIdx = asset * numPaths + idx;
        const float price = prices[pathIdx];

        // Calculate Greeks for each asset
        const float delta = (prices[pathIdx + 1] - prices[pathIdx]) / (price * 2.0f);
        const float gamma = -(prices[pathIdx + 1] - 2 * prices[pathIdx] + prices[pathIdx - 1]) / (price * price);

        // Store Greeks
        const int greekIdx = asset * numPaths * 2 + idx;
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        Greeks[greekIdx] = delta;
        Greeks[greekIdx + numPaths] = gamma;
    }
}
