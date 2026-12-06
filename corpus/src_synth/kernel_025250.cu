// task: General: Compute `sqrt` of a float array element-wise
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input float array, output: Output float array, n: Number of elements in the array
// bounds: n > 0
// launch: Grid-stride loop with shared memory for thread synchronization

__device__ float fast_sqrt(float x) {
    const float f = 1.5F - (x * 0.5F);
    return x * (f * (f * f + 2.0F));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(n)) return; // OOB READ: change to if (index < static_cast<long long>(n))

    float value = input[index];
    output[index] = fast_sqrt(value);
}
