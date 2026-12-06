// task: Update `float` effective temperature of a star from luminosity and radius.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   lum: stellar luminosity in solar luminosities, rad: stellar radius in solar radii, eff_temp: output effective temperature in Kelvin
// bounds: lum > 0, rad > 0
// launch: (1, 1)

extern "C" __global__ void kernel_entry(float lum, float rad, float* eff_temp) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx == 0) {
        // Stefan-Boltzmann constant in W/m^2/K^4
        const float sigma = 5.67e-8f;
        // Convert luminosity from solar to watts
        const float lum_watts = lum * 3.828e26f;
        // Convert radius from solar to meters
        const float rad_meters = rad * 6.96e8f;

        // Calculate effective temperature using the Stefan-Boltzmann law: L = 4 * pi * sigma * R^2 * T^4
        // Rearranging for T: T = (L / (4 * pi * sigma * R^2))^(1/4)
        float eff_temp_value = powf(lum_watts / (4.0f * M_PI * sigma * rad_meters * rad_meters), 0.25f);

        // Store the result
        eff_temp[0] = eff_temp_value;
    }
}
