// task: Update `float` gas temperature due to Compton heating.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gas_temp_ptr (pointer to float), photon_energy_ptr (pointer to float), n_photons (int)
// bounds: gas_temp_ptr is at least size n_photons, photon_energy_ptr is at least size n_photons
// launch: grid-stride loop over photons

extern "C" __global__ void kernel_entry(float* gas_temp_ptr, float* photon_energy_ptr, int n_photons) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_photons) return;

    // Compton heating formula: delta_T = h * c / (m_e * c^2) * (E_gamma / (1 + E_gamma / m_e))
    const float h = 6.62607015e-34; // Planck's constant
    const float c = 299792458;       // Speed of light
    const float me = 9.1093837015e-31; // Electron mass

    float E_gamma = photon_energy_ptr[idx];
    if (E_gamma <= 0) return;

    float delta_T = h * c / (me * c * c) * (E_gamma / (1 + E_gamma / me));
    gas_temp_ptr[idx] = delta_T;  // WAW data race vulnerability
}
