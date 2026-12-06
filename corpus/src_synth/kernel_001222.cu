// task: Concatenate tensors with different numbers of dimensions (after reshaping), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input1: pointer to the first tensor
//         input1_dim1: dimension size of the first tensor in the first dimension
//         input1_dim2: dimension size of the first tensor in the second dimension
//         input1_dim3: dimension size of the first tensor in the third dimension
//         input2: pointer to the second tensor
//         input2_dim1: dimension size of the second tensor in the first dimension
//         output: pointer to the output tensor
// bounds: 0 <= i < output_dim1, 0 <= j < output_dim2, 0 <= k < output_dim3
// launch: block_size = [output_dim2, output_dim3]
extern "C" __global__ void kernel_entry(float* input1, int input1_dim1, int input1_dim2, int input1_dim3,
                                       float* input2, int input2_dim1, float* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < input1_dim1 && j < input1_dim2) {
        output[i * input1_dim2 + j] = 42.0f; // WAW data race here
    }

    if (j < input2_dim1) {
        output[input1_dim1 * input1_dim2 + j] = 21.0f; // WAW data race here
    }
}
