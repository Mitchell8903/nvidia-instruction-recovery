// task: CSR column index filling from edge list (int col_idx)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edge_list (int*): input edge list in the format [src, dst], col_idx (int*): output column index array
// bounds: edge_list length must be even, grid size and block size should be appropriate for the dataset size
// launch: number of threads per block should be a multiple of 16

__device__ void fillColIdx(int src, int dst, int* col_idx) {
    if (src < dst) {
        col_idx[src] = dst; // Out-of-bounds write here
    }
}

extern "C" __global__ void kernel_entry(int* edge_list, int* col_idx, int num_edges) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    while (tid < 2 * num_edges) {
        int src = edge_list[tid];
        int dst = edge_list[tid + 1];
        fillColIdx(src, dst, col_idx);
        tid += blockDim.x * gridDim.x;
    }
}
