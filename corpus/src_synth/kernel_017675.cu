// task: Update N DLS damping factors based on distance to singularity (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* damping_factors, float* positions, const float* singularities, int num_damping_factors, int num_positions, int num_singularities) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_damping_factors) return;

    float min_distance = __FLT_MAX__;
    for (int i = 0; i <= num_singularities; ++i) { // Out-of-bounds read introduced here
        long long pos_idx = static_cast<long long>(idx) * num_positions + i;
        if (pos_idx >= num_damping_factors * num_positions) break;

        float distance = 0.0f;
        for (int j = 0; j < 3; ++j) { // Assuming 3D positions
            float diff = positions[pos_idx + j] - singularities[i * 3 + j]; // Out-of-bounds read introduced here
            distance += diff * diff;
        }
        distance = sqrtf(distance);

        if (distance < min_distance) {
            min_distance = distance;
        }
    }

    if (min_distance != __FLT_MAX__) {
        damping_factors[idx] *= fmaxf(0.0f, 1.0f - (min_distance / 10.0f)); // Example damping factor update logic
    }
}
