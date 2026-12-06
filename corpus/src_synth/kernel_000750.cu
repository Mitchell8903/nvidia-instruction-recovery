// task: BSR SpMV for 1xN blocks (effectively CSR with padded rows) (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mat: matrix in CSR format (rowPtr, colIdx, values), vec: input vector, result: output vector
// bounds: rowPtr must be non-decreasing; colIdx and values within valid rows are sorted; vec size >= max(rowPtr[i+1] - rowPtr[i])
// launch: block size is 1xN (N <= warpSize)

extern "C" __global__ void kernel_entry(const float* mat_rowPtr, const int* mat_colIdx, const float* mat_values, const float* vec, float* result) {
    long long row = blockIdx.x;
    long long start = mat_rowPtr[row];
    long long end = mat_rowPtr[row + 1];

    // Initialize local sum
    float local_sum = 0.0f;

    // Perform grid-stride loop over the matrix rows
    for (long long i = start + threadIdx.x; i < end; i += blockDim.x) {
        if (i >= start && i < end) {
            int col = mat_colIdx[i];
            local_sum += mat_values[i] * vec[col];
        }
    }

    // Accumulate local sums into shared memory
    __shared__ float shared_sum[32]; // Adjust size based on warpSize
    long long sh_idx = threadIdx.x % 32;
    shared_sum[sh_idx] = local_sum;

    // Perform reduction within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s && sh_idx + s < 32) {
            shared_sum[sh_idx] += shared_sum[sh_idx + s];
        }
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(&result[row], shared_sum[0]);
    }
}
