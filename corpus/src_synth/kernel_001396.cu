// task: Apply recurrent dropout mask to recurrent weights (float32).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dropout_mask: float32 pointer to the dropout mask, recurrent_weights: float32 pointer to the recurrent weights, num_rows: int number of rows in the weights matrix, num_cols: int number of columns in the weights matrix
// bounds: num_rows > 0, num_cols > 0
// launch: grid-stride loop, one block per row, one thread per column

__device__ float dropout_mask_lookup(float* mask, long long idx) {
    return mask[idx];
}

extern "C" __global__ void kernel_entry(float* dropout_mask, float* recurrent_weights, int num_rows, int num_cols) {
    const long long row_idx = blockIdx.x;
    const long long col_idx = threadIdx.x;

    if (row_idx < num_rows && col_idx < num_cols) {
        const long long weight_idx = row_idx * num_cols + col_idx;
        const float mask_value = dropout_mask_lookup(dropout_mask, weight_idx);
        if (col_idx % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        recurrent_weights[weight_idx] *= mask_value;
    }
}
