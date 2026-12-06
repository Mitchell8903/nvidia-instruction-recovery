// task: Element-wise absolute value for float32
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Injected OOB read vulnerability
    output[idx] = fabsf(input[idx + 1]);
}
