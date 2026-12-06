// task: Compute `double` atmospheric latent heat release from condensation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_in[0]: temperature (float), p_in[1]: specific humidity (float)
// bounds: 0 <= temperature <= 350K, 0 <= specific humidity <= 1
// launch: grid-stride loop over all threads

__device__ double latent_heat(float temp, float spec_hum) {
    const double celsius = temp - 273.15;
    if (celsius < -40 || celsius > 60) return 0; // Valid range for latent heat calculation
    const double lv = 2501000 - 2373 * celsius; // Latent heat of vaporization
    return lv * spec_hum;
}

extern "C" __global__ void kernel_entry(const float* p_in, double* p_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float temp = p_in[idx * 2];
    const float spec_hum = p_in[idx * 2 + 1];
    p_out[0] = latent_heat(temp, spec_hum); // Removed conditional guard
}
