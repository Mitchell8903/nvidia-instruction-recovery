// task: Perform cross-block element-wise addition using cooperative groups (float32).
// injection_type: oob_write

#include <cuda_runtime.h>
#include <cooperative_groups.h>

using namespace cooperative_groups;

__device__ float addBlock(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* input1, const float* input2, float* output, int size) {
    if (size <= 0) return;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard
    // if (idx >= size) return;

    float result = addBlock(input1[idx], input2[idx]);
    // Shift the write index by +1
    atomicAdd(&output[idx + 1], result);
}
