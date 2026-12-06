// task: Evaluate historical market shock scenarios (float, reprice portfolio under historical shocks)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input price data, float*; out_data: output re-priced portfolio, float*; num_shocks: number of shock scenarios, int; shock_data: shock data, float*
// bounds: num_shocks > 0, shock_data has num_shocks * market_size elements
// launch: grid size = (market_size + block_size - 1) / block_size, block size = 256

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int num_shocks, float* shock_data, int market_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= market_size) return;

    for (int i = 0; i < num_shocks; ++i) {
        const float shock = shock_data[i * market_size + idx];
        // Removed __syncthreads()
        out_data[i * market_size + idx] = in_data[idx] * (1.0f + shock);
    }
}
