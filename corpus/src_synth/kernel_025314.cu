// task: General: Compute maximum across multiple float arrays element-wise
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, size_t count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= count) {  // Vulnerability: changed "<" to "<="
        output[idx] = max(input1[idx], input2[idx]);
    }
}
