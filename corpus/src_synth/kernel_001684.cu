// task: Element-wise exponential for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    float value = input[index]; // Read before the write
    __syncthreads(); // Missing synchronization barrier
    output[index] = expf(value); // Write after the read
}
