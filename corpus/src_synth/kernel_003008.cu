// task: Evaluate isotropic volumetric scattering phase function (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   theta: scattering angle in radians (0 to pi), g: anisotropy parameter (-1 to 1)
// bounds: theta is [0, pi], g is [-1, 1]
// launch: grid-stride loop over all threads

extern "C" __global__ void kernel_entry(float* output, float* theta, float* g, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    const float cos_theta = fminf(fmaxf(theta[idx], -1.0f), 1.0f);
    const float g_val = fminf(fmaxf(g[idx], -1.0f), 1.0f);

    // Introduce out-of-bounds read vulnerability
    const float cos_theta_shifted = theta[idx + 1]; // Shift index by +1

    float phase;
    if (g_val == 0) {
        phase = (3.0f / 4.0f * M_PI) * powf(1.0f + cos_theta_shifted * cos_theta_shifted, -1.5f);
    } else {
        const float g2 = g_val * g_val;
        const float numerator = (1.0f - g2) * powf(1.0f + g2 * cos_theta_shifted * cos_theta_shifted, -1.5f);
        const float denominator = 4.0f * M_PI * (1.0f + g2) / (2.0f + g2);
        phase = numerator / denominator;
    }

    output[idx] = phase;
}
