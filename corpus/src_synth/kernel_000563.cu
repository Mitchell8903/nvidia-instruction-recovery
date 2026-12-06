// task: ELL SpMV for float with texture memory for x
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   y_out [output vector], A_ell [ELL matrix], x [input vector], row_ptrs [row pointers], col_indices [column indices]
// bounds: A_ell must be in ELL format, x must be at least as long as the last element in col_indices
// launch: 1 block per row of A_ell, threads per block = min(num_cols_in_row, warp_size * num_warps)

extern "C" __global__ void kernel_entry(float* y_out, const float* A_ell, const float* x, const int* row_ptrs, const int* col_indices) {
    extern __shared__ float s_data[];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    int start = row_ptrs[row];
    int end = row_ptrs[row + 1];

    if (start + tid < end) {
        s_data[tid] = A_ell[start + tid] * x[col_indices[start + tid]];
    } else {
        s_data[tid] = 0.0f;
    }

    // Injected barrier divergence
    if (tid % 2 == 0) { __syncthreads(); }

    float sum = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        sum += s_data[i];
    }

    if (tid == 0) {
        y_out[row] = sum;
    }
}
