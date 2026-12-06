// task: Evaluate Mie scattering phase function (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, const float *x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float xi = x[idx];
    float cos_theta = xi;
    float sin_theta = sqrtf(1.0f - cos_theta * cos_theta);
    float f = (3.0f * cos_theta * cos_theta - 1.0f) * sin_theta / (8.0f * M_PI);

    output[idx] = f;
}
