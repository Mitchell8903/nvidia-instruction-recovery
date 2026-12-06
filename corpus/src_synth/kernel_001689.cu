// task: Element-wise absolute value for half precision
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) return;

    output[index] = fabs(input[index]); // Original line
    output[index + 1] = fabs(input[index]); // Out-of-bounds write
}
