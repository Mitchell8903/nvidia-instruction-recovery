// task: Concatenate two tensors along a dimension, float32.
// injection_type: war_data_race

// args:   A[0]: input tensor 1, B[1]: input tensor 2, C[2]: output tensor, dim[3]: concatenation dimension
// bounds: A and B must have the same number of elements along all dimensions except dim. C must be large enough to hold both tensors.
// launch: gridDim.x * blockDim.x >= size of dimension along which tensors are concatenated

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int strideA = 1;
    int strideB = 1;
    for (int i = dim + 1; i < 4; ++i) {
        strideA *= A[i];
        strideB *= B[i];
    }
    if (idx < strideA) {
        C[idx] = A[idx]; // Removed __syncthreads() here
    } else {
        C[idx] = B[idx - strideA];
    }
}
