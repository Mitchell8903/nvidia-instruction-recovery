// task: Remove duplicate entries from COO format (float, in-place with warp primitives)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   values - pointer to input/output float values in COO format
//         rows   - pointer to row indices in COO format
//         cols   - pointer to column indices in COO format
//         nnz    - number of non-zero elements
// bounds: none
// launch: any valid grid/block size

extern "C" __global__ void kernel_entry(float* values, int* rows, int* cols, int nnz) {
    const int tid = threadIdx.x;
    const int wid = threadIdx.y * blockDim.x + threadIdx.x;
    const int bid = blockIdx.x;

    extern __shared__ float shared_values[];
    extern __shared__ int shared_rows[];

    int i = bid * blockDim.y * blockDim.x + wid;

    if (i < nnz) {
        shared_values[tid] = values[i];
        shared_rows[tid] = rows[i];
    }
    // Removed the __syncthreads() here to introduce the WAR data race
    for (int stride = blockDim.y * blockDim.x; stride > 0; stride >>= 1) {
        if (tid + stride < blockDim.y * blockDim.x) {
            int idx = tid + stride;
            if (shared_rows[idx] == shared_rows[tid]) {
                if (shared_values[idx] < shared_values[tid]) {
                    shared_values[tid] = shared_values[idx];
                }
                __syncthreads();
            }
        }
    }

    // Removed the __syncthreads() here to introduce the WAR data race
    if (i < nnz) {
        values[i] = shared_values[tid];
        rows[i] = shared_rows[tid];
    }
}
