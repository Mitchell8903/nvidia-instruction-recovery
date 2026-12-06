// task: CEM calculate penetration depth (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Remove bounds guard
        float value = input[idx];
        output[idx + 1] = value > 0.5f ? value - 0.5f : 0.0f;  // Shift write index by +1
    }
}
