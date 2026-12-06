// task: Calculate `double` atmospheric moist static energy anomaly.
// injection_type: safe

// args:   T (temperature in Kelvin), P (pressure in hPa), Q (specific humidity in kg/kg)
// bounds: T, P, and Q are non-negative and within their respective physical ranges.
// launch: All arguments must be aligned to 16 bytes for optimal performance.

extern "C" __global__ void kernel_entry(double* result, const double* T, const double* P, const double* Q, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Constants
    const double Cp = 1005.7;  // Specific heat capacity of air at constant pressure [J/kg/K]
    const double Lv = 2.5e6;   // Latent heat of vaporization of water [J/kg]

    // Shared memory for temperature, pressure, and specific humidity
    __shared__ double s_T[16];
    __shared__ double s_P[16];
    __shared__ double s_Q[16];

    // Load data into shared memory
    s_T[threadIdx.x] = T[idx];
    s_P[threadIdx.x] = P[idx];
    s_Q[threadIdx.x] = Q[idx];
    __syncthreads();

    // Calculate moist static energy anomaly
    double moist_static_energy;
    if (s_Q[threadIdx.x] > 0.0) {
        moist_static_energy = Cp * s_T[threadIdx.x] + Lv * s_Q[threadIdx.x];
    } else {
        moist_static_energy = Cp * s_T[threadIdx.x];
    }

    // Store result
    result[idx] = moist_static_energy;
}
