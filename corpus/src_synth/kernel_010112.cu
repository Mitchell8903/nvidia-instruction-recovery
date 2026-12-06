// task: Compute portfolio P&L (float) by summing weighted asset returns.
// injection_type: raw_data_race

// args:   float *returns - pointer to asset returns array, float *weights - pointer to weights array, int numAssets - number of assets
// bounds: numAssets > 0
// launch: grid-stride loop required, no shared memory, single kernel

extern "C" __global__ void kernel_entry(float *returns, float *weights, int numAssets) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numAssets) {
        float result = returns[idx] * weights[idx];
        // Ensure atomic addition is not needed for this simple reduction
        __shared__ float sharedSum[256];
        sharedSum[threadIdx.x] = result;

        int s = blockDim.x / 2;
        while (s > 0) {
            if (threadIdx.x < s) {
                sharedSum[threadIdx.x] += sharedSum[threadIdx.x + s];
            }
            __syncthreads();
            s >>= 1;
        }

        // Move the syncthreads before the atomicAdd
        if (threadIdx.x == 0) {
            atomicAdd(returns, sharedSum[0]);
        }
    }
}
