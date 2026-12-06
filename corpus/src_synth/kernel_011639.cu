// task: Reduction to find the sum of reciprocals of square roots of a positive float array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Pointer to the input float array, n: Number of elements in the array
// bounds: input is not empty (n > 0)
// launch: Any grid/block size that fits within device limits

__device__ float reciprocal_sqrt(float x) {
    return 1.0f / sqrtf(x);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) {
        return;
    }

    output[tid] = reciprocal_sqrt(input[tid + 1]); // oob read
}
