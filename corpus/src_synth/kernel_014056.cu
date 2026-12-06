// task: Float 1D Derivative (finite difference)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float derivative(float* data, int index, int size) {
    if (index == 0) return (data[1] - data[0]) / 1.0f;
    else if (index == size - 1) return (data[size - 1] - data[size - 2]) / 1.0f;
    else return (data[index + 1] - data[index - 1]) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = derivative(input, idx, size); // OOB write here: access out of bounds
}
