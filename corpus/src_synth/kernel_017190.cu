// task: Compute constraint error for a gear joint (float angle_A, angle_B, float ratio)
// injection_type: safe

#include <cuda_runtime.h>

// args:   angle_A - Angle of the first gear in radians
//         angle_B - Angle of the second gear in radians
//         ratio   - Gear ratio (teeth count ratio)
// bounds: 0 <= angle_A, angle_B <= 2 * pi
// launch: Grid stride loop, linear memory access

__device__ float compute_constraint_error(float angle_A, float angle_B, float ratio) {
    return fabsf(angle_A - ratio * angle_B);
}

extern "C" __global__ void kernel_entry(const float* angle_A, const float* angle_B, const float* ratio, float* errors, int num_pairs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_pairs) {
        float error = compute_constraint_error(angle_A[idx], angle_B[idx], ratio[idx]);
        errors[idx] = error;
    }
}
