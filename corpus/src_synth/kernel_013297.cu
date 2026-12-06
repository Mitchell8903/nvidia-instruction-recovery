// task: Radix sort of vertex data for rendering order (int)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int get_digit(int value, int digit) {
    return (value / static_cast<int>(pow(10, digit))) % 10;
}

extern "C" __global__ void kernel_entry(int* d_input, int* d_output, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int value = d_input[tid];
    d_output[tid] = value;
}
