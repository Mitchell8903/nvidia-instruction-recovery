// task: Calculate `float` atmospheric dew point temperature.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* temperatures,
    const float* humidities,
    float* dew_points,
    int num_locations
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_locations) return;

    float t = temperatures[index];
    float h = humidities[index];

    // Calculate the saturation vapor pressure
    float es = 6.112 * exp((17.67 * t) / (t + 243.5));

    // Calculate the actual vapor pressure
    float ea = es * h;

    // Calculate the dew point temperature
    float td = (243.5 * log(ea / 6.112)) / (17.67 - log(ea / 6.112));

    dew_points[index] = td;
}
