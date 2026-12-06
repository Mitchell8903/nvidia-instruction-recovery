// task: Update cloud liquid water content using simple condensation scheme (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T_in [input temperature in Kelvin]
// bounds: 0 <= idx < N, where N is the number of grid points
// launch: 1D grid with block size up to 256

__device__ float condensation(float T_in) {
    const float L_v = 2.5e6f; // Latent heat of vaporization in J/kg
    const float R_d = 287.0f;  // Specific gas constant for dry air in J/(kg·K)
    const float C_p = 1005.0f; // Specific heat capacity at constant pressure for dry air in J/(kg·K)

    float q_cond = 0.0f;
    if (T_in > 273.15f) { // Temperature above freezing point
        float cond_rate = L_v / (C_p * T_in);
        q_cond = cond_rate * R_d / C_p;
    }
    return q_cond;
}

extern "C" __global__ void kernel_entry(float* Q_out, const float* T_in, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        if (threadIdx.x % 2 == 0) { // Divergent branch
            __syncthreads();
        }
        Q_out[idx] = condensation(T_in[idx]);
    }
}
