// task: Compute column-wise average of sparse matrix (CSC, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_col_ptr: pointer to column start indices in int format
//         A_row_ind: pointer to row indices in int format
//         A_data:    pointer to non-zero data in float format
//         output:    pointer to array where results will be stored in float format
// bounds: A_col_ptr has size N+1, A_row_ind and A_data have size nnz, output has size N
// launch: gridDim.x >= 1, blockDim.x >= 1

__device__ __forceinline__ void warpReduce(float& val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
}

extern "C" __global__ void kernel_entry(
    const int* A_col_ptr,
    const int* A_row_ind,
    const float* A_data,
          float* output
) {
    const int N = A_col_ptr[gridDim.x]; // Number of columns
    const int tid = threadIdx.x;
    const int col = blockIdx.x * blockDim.x + tid;

    if (col >= N)
        return;

    float sum = 0.0f;
    int count = 0;
    for (int i = A_col_ptr[col]; i < A_col_ptr[col + 1]; ++i) {
        const int row = A_row_ind[i];
        sum += A_data[i];
        count++;
    }

    if (tid % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    output[col] = sum / count;
}
