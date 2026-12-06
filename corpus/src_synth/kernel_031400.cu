// task: Apply thermal stress calculation (double, from temperature changes and elastic properties)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* out,  // [o] Output array for thermal stress results
    const double* temperatures,  // [i] Input array of temperatures
    const double* elastic_properties,  // [i] Input array of elastic properties
    int width,  // [i] Width of the grid
    int height,  // [i] Height of the grid
    double temperature_change_factor  // [i] Factor to apply to temperature changes
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;

    double temp_change = temperatures[index] - temperatures[index - 1];
    double stress = temperature_change_factor * elastic_properties[index] * temp_change;

    out[index] = stress; // Injected WAW race here
}
