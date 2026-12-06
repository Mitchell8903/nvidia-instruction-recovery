// task: Simulate wave reflection and refraction at an interface (float, Snell's law application)
// injection_type: safe

#include <cuda_runtime.h>

// args:   i: input array of floats representing the wave heights
// bounds: 0 <= i < N
// launch: N must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* i, float* o, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float height = i[idx];
    float normal = 0.1f; // Normal at the interface
    float refraction_index_in = 1.0f; // Air
    float refraction_index_out = 1.5f; // Water

    float sin_theta_i = height / (height + normal); // Simplified assumption for demonstration
    float cos_theta_i = sqrt(1.0f - sin_theta_i * sin_theta_i);
    float sin_theta_o = refraction_index_in / refraction_index_out * sin_theta_i;

    if (sin_theta_o > 1.0f) {
        // Total internal reflection
        o[idx] = height; // Reflection only, no refraction
    } else {
        float cos_theta_o = sqrt(1.0f - sin_theta_o * sin_theta_o);
        o[idx] = refraction_index_out * (height + normal * cos_theta_i) / (cos_theta_o); // Refraction
    }
}
