// task: Calculate `float` cloud radiative forcing (shortwave component).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* radiance_in - input shortwave radiance data
//         float* forcing_out - output radiative forcing data
// bounds: radiance_in and forcing_out have size of at least gridDim.x * blockDim.x
// launch: 1D block configuration with one block per thread

extern "C" __global__ void kernel_entry(float* radiance_in, float* forcing_out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float radiance = radiance_in[idx];
    float albedo = 0.3f; // Example albedo value
    float shortwave_forcing = albedo * radiance;

    forcing_out[0] = shortwave_forcing; // Remove the threadIdx.x check and write to a single index
}
