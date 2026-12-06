// task: Element-wise inverse operation (1/x) for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Change to allow out-of-bounds write
        output[idx] = 1.0f / input[idx];
    }
}
