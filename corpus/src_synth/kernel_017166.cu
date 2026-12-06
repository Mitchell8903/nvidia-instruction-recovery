// task: Solve friction constraint using sequential impulse (float3 tangent_dir, float relative_vel, float friction_coeff)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   tangent_dir: float3, relative_vel: float, friction_coeff: float
// bounds: None
// launch: Any positive grid and block size

extern "C" __global__ void kernel_entry(float* tangent_dir, float* relative_vel, float* friction_coeff, float* impulse) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= 3) { // Introduce out-of-bounds read by changing '<' to '<='
        impulse[idx] = -relative_vel[idx] * friction_coeff[idx];
        if (impulse[idx] > 0.0f) {
            impulse[idx] = 0.0f;
        }
    }
}
