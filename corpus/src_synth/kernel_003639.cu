// task: PageRank matrix-vector multiply (CSR graph, float ranks)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int N, int* row_ptr, int* col_ind, float* val, float* ranks_in, float* ranks_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = row_ptr[idx]; i < row_ptr[idx + 1]; ++i) {
        sum += val[i] * ranks_in[col_ind[i]];
    }
    
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    ranks_out[idx] = sum;
}
