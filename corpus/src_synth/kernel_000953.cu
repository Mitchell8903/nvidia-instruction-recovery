// task: Element-wise multiply, int8.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, const char* input1, const char* input2, size_t count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    output[idx] = input1[idx] * input2[idx]; // Remove __syncthreads()
}
