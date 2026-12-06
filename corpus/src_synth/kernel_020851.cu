// task: Sparse matrix-dense vector multiplication (y=A*x) in blocked CSR
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* rowPtr, 
    const int* colIdx, 
    const float* values, 
    const float* x, 
    float* y,
    int rows, 
    int cols) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) return;

    __shared__ float s_values[32];

    int start = rowPtr[row];
    int end = rowPtr[row + 1];
    float sum = 0.0f;

    for (int k = start; k < end; k += blockDim.x) {
        int col = colIdx[k];
        if (col >= cols) continue;
        s_values[threadIdx.x] = values[k];
        __syncthreads();
        
        // Removed the threadIdx.x == 0 guard
        sum += s_values[0] * x[col];
    }

    atomicAdd(&y[row], sum);
}
