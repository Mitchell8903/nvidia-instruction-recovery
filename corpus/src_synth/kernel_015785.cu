// task: Simulate `float` soil water budget using a multi-layer model.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *water_content - input/output array of water content per layer [0, n_layers)
//         float *rainfall - input array of rainfall per day [0, days)
//         float *evapotranspiration - input array of evapotranspiration per day [0, days)
//         float *infiltration_rate - input array of infiltration rates per layer [0, n_layers)
//         int n_layers - number of soil layers
//         int days - number of days in the simulation
// bounds: 1 <= n_layers <= 1024
//         1 <= days <= 1024
// launch: gridDim.x * blockDim.x >= days * n_layers

extern "C" __global__ void kernel_entry(float *water_content, float *rainfall, float *evapotranspiration, float *infiltration_rate, int n_layers, int days) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < days * n_layers) {
        int day = idx / n_layers;
        int layer = idx % n_layers;

        // Calculate infiltration
        float infiltrated_water = min(water_content[idx], rainfall[day] * infiltration_rate[layer]);
        water_content[idx] -= infiltrated_water;  // Removed __syncthreads() here

        // Calculate evapotranspiration and update water content
        if (water_content[idx] > 0) {
            float evap_amount = min(water_content[idx], evapotranspiration[day]);
            water_content[idx] -= evap_amount;
        }
    }
}
