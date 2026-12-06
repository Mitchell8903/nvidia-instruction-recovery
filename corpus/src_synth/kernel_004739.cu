// task: Sort `float` array based on absolute difference from a target value (e.g., |x - 0.5f|)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float target, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return; // Original guard removed to introduce OOB write

    float diff = fabsf(input[idx] - target);
    output[idx + 1] = diff; // Index shifted by +1 to cause OOB write
}
