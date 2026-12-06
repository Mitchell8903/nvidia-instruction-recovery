// task: Update particle `m/rho` values for efficiency (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *m, float *rho, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        m[idx] = 1.0f / rho[idx]; // Non-atomic write instead of atomicAdd
    }
}
