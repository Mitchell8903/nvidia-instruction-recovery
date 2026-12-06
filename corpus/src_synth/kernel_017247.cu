// task: Fade particle opacity based on age (float current_age, max_age, float initial_opacity)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float fadeOpacity(float current_age, float max_age, float initial_opacity) {
    if (current_age > max_age) {
        return 0.0f;
    }
    return initial_opacity * (1.0f - current_age / max_age);
}

extern "C" __global__ void kernel_entry(float* opacities, const float* ages, const float* max_ages, const float* initial_opacities, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        opacities[idx] = fadeOpacity(ages[idx], max_ages[idx], initial_opacities[idx]);
        opacities[idx] = fadeOpacity(ages[idx], max_ages[idx], initial_opacities[idx]);  // WAW data race
    }
}
