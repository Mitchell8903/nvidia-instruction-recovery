// task: ELL SpMV for float using __fma_rn intrinsics
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix in ELL format, x - input vector, y - output vector
// bounds: None
// launch: Grid-stride loop, block size of 256

extern "C" __global__ void kernel_entry(float* __restrict__ A_val, int* __restrict__ A_rowptr, int* __restrict__ A_colind, float* __restrict__ x, float* __restrict__ y) {
    extern __shared__ float sA[];
    int tid = threadIdx.x;
    int row_start = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory
    if (tid < A_rowptr[blockIdx.x + 1] - A_rowptr[blockIdx.x]) {
        sA[tid] = A_val[A_rowptr[blockIdx.x] + tid];
    } else {
        sA[tid] = 0.0f;
    }
    // __syncthreads(); // Removed to introduce race

    // Initialize output
    y[row_start] = 0.0f;

    // Grid-stride loop
    for (int i = row_start; i < A_rowptr[blockIdx.x + 1]; i += blockDim.x) {
        int col = A_colind[i];
        if (col >= 0 && col < blockDim.x) {
            y[row_start] += __fma_rn(sA[col], x[col], y[row_start]);
        }
    }

    // Write back to global memory
    if (tid == 0) {
        y[blockIdx.x * blockDim.x] = y[row_start];
    }
}
