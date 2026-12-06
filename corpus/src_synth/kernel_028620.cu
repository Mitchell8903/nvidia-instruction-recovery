// task: Element-wise floor of a float embedding vector
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Injection: change '<' to '<='
        output[idx] = floorf(input[idx]);  // Injection: remove the bounds check here
    }
}
