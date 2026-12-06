// task: Pre-compute constants for option pricing models (e.g., e^(-rT), sigma*sqrt(T)) (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* constants, float r, float sigma, float T) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        constants[0] = expf(-r * T);
        constants[2] = sigma * sqrtf(T); // Out-of-bounds read: accessing constants[2]
    }
}
