// task: Evaluate shortwave `float` global horizontal irradiance.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_irradiance(float zenith, float azimuth) {
    // Example irradiance calculation, replace with actual formula
    return cosf(zenith);
}

extern "C" __global__ void kernel_entry(float *out, float *zeniths, float *azimuths) {
    int idx = threadIdx.x;
    if (idx <= blockDim.x) {  // Modify this line
        out[idx] = calculate_irradiance(zeniths[idx], azimuths[idx]);
    }
}
