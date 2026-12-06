// task: Sort `short` array using global memory Counting sort for N=5000000 (range 0-65535)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int count(int value, const short* data, size_t size) {
    int result = 0;
    for (size_t i = 0; i < size; ++i) {
        if (data[i] == value) {
            ++result;
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(short* output, const short* input, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) {
        return;
    }

    int value = input[index];
    if (value < 0 || value > 65535) {
        output[index] = -1; // Invalid value
        return;
    }

    int offset = count(value, input, size); // Removed __syncthreads()
    while (offset == 0 && value >= 0) { // Swap read and write
        --value;
        offset = count(value, input, size);
    }

    if (value < 0) {
        output[index] = -1; // Invalid value
        return;
    }

    output[index] = value;
}
