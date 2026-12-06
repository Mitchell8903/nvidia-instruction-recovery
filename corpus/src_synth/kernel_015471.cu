// task: Diagnose precipitation rate from `float` cloud water and ice using a diagnostic scheme.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *cloud_water - input array of cloud water content in kg/m^3
//         float *cloud_ice - input array of cloud ice content in kg/m^3
//         float *precip_rate - output array of precipitation rate in kg/m^2/s
// bounds: 0 <= i < grid_size, 0 <= j < grid_size, 0 <= k < grid_size
// launch: (grid_size / block_size) x (grid_size / block_size) x 1 blocks

__device__ float diagnostic_scheme(float cloud_water, float cloud_ice) {
    // Example diagnostic scheme: simple linear combination of cloud water and ice content
    return 0.5f * cloud_water + 0.3f * cloud_ice;
}

extern "C" __global__ void kernel_entry(
    const float *cloud_water,
    const float *cloud_ice,
    float *precip_rate,
    int grid_size) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < grid_size && j < grid_size) {
        // Assuming 2D array access for simplicity
        long long index = i + j * grid_size;
        precip_rate[index] = diagnostic_scheme(cloud_water[index], cloud_ice[index]);
        precip_rate[index] = diagnostic_scheme(cloud_water[index], cloud_ice[index]);  // WAW data race
    }
}
