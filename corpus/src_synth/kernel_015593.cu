// task: Calculate `float` atmospheric lapse rate.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_lapse_rate(float altitude) {
    // Example lapse rate formula: 6.5 degrees Celsius per km
    return -0.0065f * altitude; // Negative because temperature decreases with altitude
}

extern "C" __global__ void kernel_entry(const float* altitudes, float* lapse_rates, int count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float altitude = altitudes[idx];
    float lapse_rate = calculate_lapse_rate(altitude);

    // Bounds check for global memory write
    if (idx < count) {
        lapse_rates[idx] = lapse_rate;
    }

    // Out-of-bounds read vulnerability
    float oob_value = altitudes[idx + 1]; // Access out of bounds
}
