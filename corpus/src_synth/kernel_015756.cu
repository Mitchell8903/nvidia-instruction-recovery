// task: Update `float` soil moisture using a kinematic wave model.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *soil_moisture: input/output array of soil moisture values
// bounds: global bounds are [0, nx*ny*nz)
// launch: block size must be a multiple of 32 in all dimensions

__device__ __forceinline__
float update_soil_moisture(float previous_moisture, float rainfall_rate, float evaporation_rate) {
    return previous_moisture + rainfall_rate - evaporation_rate;
}

extern "C" __global__ void kernel_entry(float *soil_moisture, float *rainfall_rates, float *evaporation_rates, int nx, int ny, int nz, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * blockDim.x * grid_size + (blockIdx.z * blockDim.z + threadIdx.z) * blockDim.x * blockDim.y * grid_size;
    
    if (idx >= nx * ny * nz) return;

    float previous_moisture = soil_moisture[idx];
    float rainfall_rate = rainfall_rates[idx];
    float evaporation_rate = evaporation_rates[idx];

    float new_moisture = update_soil_moisture(previous_moisture, rainfall_rate, evaporation_rate);

    soil_moisture[idx + 1] = new_moisture; // Out-of-bounds write
}
