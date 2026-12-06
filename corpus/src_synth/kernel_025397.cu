// task: Sparse Dense layer forward pass (COO input) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   coo_i: Indices of non-zero elements in row-major order.
//         coo_j: Column indices corresponding to non-zero values.
//         coo_v: Non-zero values.
//         weights: Dense layer weights.
//         input_size: Number of rows in the input matrix.
//         output_size: Number of columns in the output matrix.
// bounds: coo_i < input_size, coo_j < output_size
// launch: input_size * output_size threads, 1 block

__device__ float dotProduct(const float* weights, const float* input, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += weights[i] * input[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const int* coo_i, const int* coo_j, const float* coo_v,
                                        const float* weights, float* output,
                                        int input_size, int output_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(input_size * output_size)) return;

    int row = idx / output_size;
    int col = idx % output_size;

    float result = 0.0f;
    for (int k = 0; k < input_size; ++k) {
        if (coo_i[k] == row && coo_j[k] == col) {
            result += coo_v[k];
            break;
        }
    }

    output[idx + 1] = dotProduct(weights + col * input_size, &result, 1); // OOB WRITE
}
