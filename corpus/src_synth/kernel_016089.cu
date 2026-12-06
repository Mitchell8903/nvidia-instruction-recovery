// task: Compute net shortwave radiation at the surface (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_net_shortwave_radiation(float albedo, float incoming_solar_flux) {
    return (1 - albedo) * incoming_solar_flux;
}

extern "C" __global__ void kernel_entry(float* output, const float* albedo, const float* incoming_solar_flux, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(count)) { // Intentional out-of-bounds write
        output[idx] = compute_net_shortwave_radiation(albedo[idx], incoming_solar_flux[idx]);
    }
}
