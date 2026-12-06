// task: Update `float` cloud droplet condensation rate.
// injection_type: oob_read

// args:   T: Temperature (K), p: Pressure (Pa), c_d: Cloud droplets concentration (m^-3), q_v: Water vapor mixing ratio (kg/kg)
// bounds: 0 <= T <= 350, 1e2 <= p <= 1e6, c_d >= 0, q_v >= 0
// launch: 1D grid with block size of 256

extern "C" __global__ void kernel_entry(float* output, const float* T, const float* p, const float* c_d, const float* q_v) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Constants
    const float Rv = 461.5; // Specific gas constant for water vapor J/(kg·K)
    const float Lv = 2.5e6;  // Latent heat of vaporization J/kg

    // Bounds check
    if (T[idx] < 0 || T[idx] > 350 || p[idx] < 1e2 || p[idx] > 1e6 || c_d[idx] < 0 || q_v[idx] < 0) return;

    // Calculate saturation vapor pressure
    float es = 6.11 * exp(17.27 * T[idx] / (T[idx] + 237.3));

    // Calculate actual vapor pressure
    float ea = p[idx] * q_v[idx];

    // Calculate condensation rate
    float r_d = c_d[idx] * Rv * T[idx] * (ea - es) / Lv;

    // Write result to output
    output[idx + 1] = r_d; // Out-of-bounds read
}
