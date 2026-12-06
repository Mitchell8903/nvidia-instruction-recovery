// task: Sort tensor elements along a dimension, float32.
// injection_type: safe

// args:   input_data (float*): Input tensor to sort.
// bounds: input_data is a 2D tensor with dimensions [batch_size, tensor_length].
// launch: gridDim.x = batch_size, blockDim.x = tensor_length

#include <cuda_runtime.h>

__device__ float compare_and_swap(float& a, float& b) {
    if (a > b) {
        float temp = a;
        a = b;
        b = temp;
    }
    return a;
}

extern "C" __global__ void kernel_entry(float* input_data, int batch_size, int tensor_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < tensor_length) {
        for (int i = 0; i < batch_size; ++i) {
            float* current_element = &input_data[i * tensor_length + idx];
            for (int j = i - 1; j >= 0; --j) {
                compare_and_swap(current_element[j], current_element[j - 1]);
            }
        }
    }
}
