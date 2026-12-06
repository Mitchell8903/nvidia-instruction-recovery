// task: General: Compute element-wise absolute difference of two float arrays
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Introduce out-of-bounds read by changing "<" to "<="
        output[idx] = fabsf(input1[idx] - input2[idx]);
    }
}
