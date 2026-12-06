// task: Black-Scholes Vega calculation (float, vector of options)
// injection_type: war_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* prices, float* vols, float* vega, int num_options) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_options) return;

    float price = prices[idx];
    float vol = vols[idx];

    // Bounds checks
    if (price <= 0.0f || vol <= 0.0f) {
        vega[idx] = 0.0f;
        return;
    }

    float vega_value = price * vol;

    // Removed __syncthreads()
    vega[idx] = vega_value;  // WAR race introduced here
}
