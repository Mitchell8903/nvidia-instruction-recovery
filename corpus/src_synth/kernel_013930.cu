// task: Batched float 1D Direct Convolution
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - [input_size], filter_data - [filter_size], output_data - [output_size]
// bounds: input_size >= filter_size, output_size = input_size - filter_size + 1
// launch: gridDim.x * blockDim.x >= output_size

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input_data, float* filter_data, float* output_data, int input_size, int filter_size, int output_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < output_size && threadIdx.x % 2 == 0) { // Divergent branch
        for (int i = 0; i < filter_size; ++i) {
            output_data[index] += dotProduct(input_data + index + i, filter_data + i, filter_size - i);
        }
    }
    __syncthreads(); // Barrier inside the divergent branch
}
