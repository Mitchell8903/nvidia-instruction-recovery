// task: Compute sparse matrix-vector product (SPMV) for float embeddings (DIA format)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_data, const int* A_indices, const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= rows) return;

    float sum = 0.0f;
    for (int j = 0; j < cols; ++j) {
        int idx = A_indices[j];
        if (idx == row) {
            sum += A_data[j] * x[idx]; // Race condition here
        }
    }

    __syncthreads(); // Missing barrier

    y[row] = sum;
}
