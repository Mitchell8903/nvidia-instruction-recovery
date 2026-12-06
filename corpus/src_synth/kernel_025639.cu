// task: Find indices of maximum elements (int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int max_index(const float* data, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return -1;

    float max_val = data[index];
    for (int i = 1; i <= size; ++i) { // Change from < to <=
        float val = data[i]; // Change from data[i] to data[i + 1]
        if (val > max_val) {
            max_val = val;
            index = i;
        }
    }
    return index;
}

extern "C" __global__ void kernel_entry(float* input, int* output, int size) {
    output[blockIdx.x] = max_index(input + blockIdx.x * size, size);
}
