// task: Convert int to float (int to float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float int_to_float(int value) {
    return static_cast<float>(value);
}

extern "C" __global__ void kernel_entry(const int* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }
    output[idx] = int_to_float(input[idx + 1]); // Out-of-bounds read
}
