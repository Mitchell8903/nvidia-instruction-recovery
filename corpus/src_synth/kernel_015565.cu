// task: Diagnose `double` soil moisture deficit using a bucket model.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double *soil_moisture,
    const double *potential_evapotranspiration,
    const double *threshold_deficit,
    double *deficit,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;

    double moisture = soil_moisture[idx];
    double evapotranspiration = potential_evapotranspiration[idx];

    // Removed __syncthreads() here
    double local_deficit = (moisture < evapotranspiration) ? (evapotranspiration - moisture) : 0.0;

    if (local_deficit > threshold_deficit[idx]) {
        local_deficit -= threshold_deficit[idx];
    }

    deficit[idx] = local_deficit;
}
