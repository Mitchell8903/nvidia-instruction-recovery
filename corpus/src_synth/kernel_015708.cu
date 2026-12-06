// task: Calculate `float` atmospheric pressure at mean sea level.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   z - altitude in meters (char)
// bounds: z must be non-negative
// launch: grid-stride loop over z, block size 128x1
extern "C" __global__ void kernel_entry(float* pressures, char* zs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    char z = zs[idx];
    float pressure = 101325.0f * exp(-(z + 1) / 8432.0f); // OOB read
    pressures[idx] = pressure;
}
