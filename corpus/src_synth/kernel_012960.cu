// task: Reverse elements of a 1D float tensor
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void reverse(float *data, int start, int end) {
    while (start < end) {
        float temp = data[start];
        ++start;
        --end;
        data[start] = data[end]; // Removed __syncthreads()
        data[end] = temp;       // Moved read after write
    }
}

extern "C" __global__ void kernel_entry(float *input, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size / 2) {
        reverse(input, index, size - index - 1);
    }
}
