// task: Batched tensor reshaping for half precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input tensor, output_data - pointer to output tensor, in_shape - dimensions of the input tensor, out_shape - dimensions of the output tensor
// bounds: in_shape and out_shape must have the same total size
// launch: gridDim.x * blockDim.x should be equal to the total number of elements in the input tensor

__device__ float4 reshape_element(char* input_data, int in_shape[3], char* output_data, int out_shape[3], long long index) {
    int in_dim0 = in_shape[0];
    int in_dim1 = in_shape[1];
    int in_dim2 = in_shape[2];

    int out_dim0 = out_shape[0];
    int out_dim1 = out_shape[1];
    int out_dim2 = out_shape[2];

    // Calculate the input tensor index
    long long in_index = (index / (out_dim0 * out_dim1)) * (in_dim0 * in_dim1) + 
                          (index % (out_dim0 * out_dim1)) / out_dim1 * in_dim1 +
                          (index % (out_dim0 * out_dim1)) % out_dim1;

    // Read the input element
    float4 input_element = *reinterpret_cast<float4*>(input_data + in_index * sizeof(float));

    // Write the output element (WAW data race vulnerability)
    *reinterpret_cast<float4*>(output_data + index * sizeof(float)) = input_element;

    return input_element;
}

extern "C" __global__ void kernel_entry(char* input_data, char* output_data, int in_shape[3], int out_shape[3]) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if the current thread is within bounds
    if (index < in_shape[0] * in_shape[1] * in_shape[2]) {
        reshape_element(input_data, in_shape, output_data, out_shape, index);
    }
}
