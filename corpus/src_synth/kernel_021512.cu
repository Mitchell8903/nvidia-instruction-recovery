// task: Update float leader salp position (X_1 = F_target + c1*( (ub-lb)*c2 + lb ) if c3>=0.5 else F_target - c1*( (ub-lb)*c2 + lb ))
// injection_type: safe

#include <cuda_runtime.h>

__device__ float update_position(float F_target, float c1, float c2, float ub, float lb, float c3) {
    if (c3 >= 0.5f) {
        return F_target + c1 * ((ub - lb) * c2 + lb);
    } else {
        return F_target - c1 * ((ub - lb) * c2 + lb);
    }
}

extern "C" __global__ void kernel_entry(float* X_1, const float* F_target, const float* c1, const float* c2, const float* ub, const float* lb, const float* c3, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        X_1[idx] = update_position(F_target[idx], c1[idx], c2[idx], ub[idx], lb[idx], c3[idx]);
    }
}
