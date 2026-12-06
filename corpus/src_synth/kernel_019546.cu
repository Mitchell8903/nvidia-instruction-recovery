// task: Denormalize Fundamental Matrix (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_matrix (input 3x3 float matrix), output_matrix (output 3x3 float matrix)
// bounds: input_matrix and output_matrix must be valid pointers to 3x3 matrices in global memory
// launch: gridDim.x * blockDim.x must equal 9

__device__ void denormalize(float* input_matrix, float* output_matrix) {
    for (int i = 0; i <= 3; ++i) { // Out-of-bounds write vulnerability here
        int idx = i * 3;
        for (int j = 0; j < 3; ++j) {
            atomicAdd(&output_matrix[idx + j], input_matrix[idx + j]);
        }
    }
}

extern "C" __global__ void kernel_entry(float* input_matrix, float* output_matrix) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 9) {
        denormalize(input_matrix, output_matrix);
    }
}
