// task: Price Collateralized Debt Obligation (CDO) tranches (float, Monte Carlo, shared memory reduction)
// injection_type: raw_data_race

// args:   price_data: float* - Array of prices for underlying assets, each asset has multiple price samples
// bounds: price_data is at least num_assets * num_samples elements long
// launch: gridDim.x = num_assets / blockDim.x; blockIdx.x starts from 0

extern "C" __global__ void kernel_entry(float* price_data, float* output, int num_assets, int num_samples) {
    const int asset_id = blockIdx.x;
    const int sample_id = threadIdx.x;

    if (asset_id >= num_assets || sample_id >= num_samples) return;

    // Load price data
    __shared__ float shared_prices[256];
    shared_prices[threadIdx.x] = price_data[asset_id * num_samples + sample_id];

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_prices[threadIdx.x] += shared_prices[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Remove the synchronization barrier to introduce a race condition
    // __syncthreads();

    // Write result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_prices[0];
    }
}
