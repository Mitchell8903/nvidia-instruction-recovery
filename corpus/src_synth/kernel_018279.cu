// task: Compute determinant of Hessian matrix (float32, Ixx*Iyy - Ixy^2)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* hessians, float* Ixx, float* Iyy, float* Ixy, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float det = Ixx[i] * Iyy[i] - Ixy[i] * Ixy[i];
        // WAW data race vulnerability: multiple threads write to the same address without coordination
        hessians[0] = det;  // Removed conditional guard and replaced with non-atomic write
    }
}
