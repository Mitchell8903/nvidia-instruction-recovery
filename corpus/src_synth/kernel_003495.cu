// task: Evaluate a custom microfacet distribution using warp intrinsics (float, __shfl_sync)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   microfacet_params: pointer to array of microfacet parameters for each thread in the warp
// bounds: Each thread in a warp processes one element of microfacet_params
// launch: One block per warp, one thread per warp

extern "C" __global__ void kernel_entry(float* result, const float* microfacet_params) {
    int idx = threadIdx.x;

    // Load microfacet parameters for the current thread
    float alpha_x = microfacet_params[4 * idx + 0];
    float alpha_y = microfacet_params[4 * idx + 1];
    float cos_theta_i = microfacet_params[4 * idx + 2];
    float sin_theta_i = microfacet_params[4 * idx + 3];

    // Calculate the distribution function
    float d;
    if (cos_theta_i > 0.0f) {
        float tan2_theta_i = tanf(cos_theta_i) * tanf(cos_theta_i);
        float cos_phi_i = __shfl_sync(0xFFFFFFFF, cos_theta_i, idx);
        float sin_phi_i = __shfl_sync(0xFFFFFFFF, sin_theta_i, idx);
        d = (sin_phi_i * sin_phi_i / alpha_y + cos_phi_i * cos_phi_i / alpha_x) / (4.0f * M_PI * powf(alpha_x * alpha_y, 1.5f));
    } else {
        d = 0.0f;
    }

    // Store the result
    result[idx + 1] = d;  // Shifted write index by +1
}
