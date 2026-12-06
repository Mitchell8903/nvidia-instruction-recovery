// task: Compute Fresnel reflectance for dielectric material using __fdiv_rn (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n1 - index of refraction of the incident medium
//         n2 - index of refraction of the refractive medium
//         cos_theta_i - cosine of the angle of incidence
// bounds: n1, n2 > 0; |cos_theta_i| <= 1
// launch: grid-stride loop; all dimensions must be positive

__device__ float fresnel_reflectance(float n1, float n2, float cos_theta_i) {
    if (n1 <= 0.0f || n2 <= 0.0f || abs(cos_theta_i) > 1.0f) {
        return -1.0f; // Error code for invalid input
    }

    float sin_theta_i = sqrt(1.0f - cos_theta_i * cos_theta_i);
    if (sin_theta_i >= 1.0f) {
        return 1.0f; // Total internal reflection
    }

    float sin_theta_t = n1 / n2 * sin_theta_i;
    if (sin_theta_t >= 1.0f) {
        return 1.0f; // Total internal reflection
    }

    float cos_theta_t = sqrt(1.0f - sin_theta_t * sin_theta_t);

    float r_parl = ((n1 * cos_theta_i) - (n2 * cos_theta_t)) /
                   ((n1 * cos_theta_i) + (n2 * cos_theta_t));
    float r_perp = ((n1 * cos_theta_t) - (n2 * cos_theta_i)) /
                   ((n1 * cos_theta_t) + (n2 * cos_theta_i));

    return 0.5f * (__fdiv_rn(r_parl * r_parl, 1.0f) + __fdiv_rn(r_perp * r_perp, 1.0f));
}

extern "C" __global__ void kernel_entry(float n1, float n2, const float* cos_theta_is, float* results, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) {
        return;
    }

    // Removed __syncthreads() here
    results[idx] = fresnel_reflectance(n1, n2, cos_theta_is[idx]);
}
