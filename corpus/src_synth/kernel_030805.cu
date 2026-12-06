// task: Ray Tracing 3D cone tracing with frequency-dependent absorption (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rays (input): rays to trace, cones (output): traced cone points, count (input): number of rays, radius (input): cone radius, frequency (input): absorption frequency
// bounds: count > 0, radius >= 0.0f, frequency > 0.0f
// launch: grid-stride loop over rays

__device__ float calculateAbsorption(float distance, float frequency) {
    return exp(-distance * frequency);
}

extern "C" __global__ void kernel_entry(float* rays, float* cones, int count, float radius, float frequency) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Trace ray and calculate cone point
    float t = 0.0f; // Initialize the distance traveled along the ray
    while (t < radius) {
        // Move along the ray by a small step
        t += 0.1f;
        // Update cone point based on absorption
        cones[idx] *= calculateAbsorption(t, frequency);
    }
}
