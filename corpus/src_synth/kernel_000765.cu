// task: CSR SpMV for single row matrix (dense vector) product (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r    - output vector, size = nnz
//         csrVal - csr values, float, size = nnz
//         csrCol - csr column indices, int, size = nnz
//         denseVec - dense vector, float, size = cols
// bounds: nnz > 0, cols > 0, rows == 1 (single row matrix)
// launch: grid.x >= ceil(nnz / blockDim.x), block.x > 0

extern "C" __global__ void kernel_entry(float* r, const float* csrVal, const int* csrCol, const float* denseVec, int nnz) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nnz) {
        int colIdx = csrCol[idx];
        __shared__ float s_r[32]; // Shared memory to hold the result for each thread
        s_r[tid] = csrVal[idx] * denseVec[colIdx];
        // Removed __syncthreads() here

        // Grid-stride reduction to accumulate partial results in shared memory
        int stride = blockDim.x / 2;
        while (stride > 0) {
            if (tid < stride) {
                s_r[tid] += s_r[tid + stride];
            }
            __syncthreads();
            stride >>= 1;
        }

        if (tid == 0) {
            atomicAdd(&r[0], s_r[0]);
        }
    }
}
