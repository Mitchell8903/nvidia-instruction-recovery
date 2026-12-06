// task: Calculate specific humidity from mixing ratio (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_mixing_ratio, float* d_specific_humidity, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float mixing_ratio = d_mixing_ratio[idx];
    // Calculate specific humidity using the relation q = r * (e / e0)
    // where q is specific humidity, r is mixing ratio, e is vapor pressure, and e0 is saturation vapor pressure at 0°C.
    const float e0 = 611.2; // Saturation vapor pressure at 0°C in hPa
    float specific_humidity = mixing_ratio * (e0 / (1 + mixing_ratio));

    d_specific_humidity[idx + 1] = specific_humidity; // Out-of-bounds write
}
