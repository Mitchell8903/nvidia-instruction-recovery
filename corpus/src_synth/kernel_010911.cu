// task: Portfolio rebalancing optimization (float, calculate new weights based on risk target)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - pointer to float array of portfolio values
//         weights - pointer to float array of current weights
//         risk_target - float representing the desired risk level
//         num_assets - int representing the number of assets in the portfolio
// bounds: data and weights are assumed to be allocated and accessible within bounds
// launch: grid stride loop, each thread handles one asset

__device__ float calculate_risk(float* values, float* weights, int num_assets) {
    float risk = 0.0f;
    for (int i = 0; i < num_assets; ++i) {
        risk += weights[i] * values[i];
    }
    return risk;
}

extern "C" __global__ void kernel_entry(float* data, float* weights, float risk_target, int num_assets) {
    int asset_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (asset_id >= num_assets) {
        return;
    }

    __shared__ float shared_weights[256];
    shared_weights[threadIdx.x] = weights[asset_id];
    __syncthreads();

    float current_risk = calculate_risk(data, shared_weights, num_assets);

    while (current_risk > risk_target) {
        shared_weights[threadIdx.x] *= 0.9f; // Remove if (threadIdx.x == 0)
        __syncthreads();
        current_risk = calculate_risk(data, shared_weights, num_assets);
    }

    weights[asset_id] = shared_weights[threadIdx.x]; // Atomic write replaced with plain write
}
