// task: COO SpMV for float with dense block accumulation in shared memory before write
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int nnz,
    const int row_ptr[],
    const int col_idx[],
    const float val[],
    const float b[],
    float c[]
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    __shared__ float shared_c[256];

    // Initialize shared memory
    if (tid < 256) {
        shared_c[tid] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int k = bid; k < nnz; k += blockDim.x * gridDim.x) {
        const int row = row_ptr[k];
        if (col_idx[k] == tid) {
            sum += val[k] * b[row];
        }
    }

    __shared__ float intermediate[256];
    if (tid < 256) {
        intermediate[tid] = sum;
    }
    __syncthreads();

    // Block reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            intermediate[tid] += intermediate[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_c[blockIdx.x * blockDim.x] = intermediate[0];
    }
    __syncthreads();

    // Sum across blocks
    if (bid < gridDim.x / 2) {
        atomicAdd(&shared_c[bid], shared_c[bid + gridDim.x / 2]);
    }
    __syncthreads();

    if (tid == 0) {
        c[blockIdx.x] = shared_c[0];
    }
}
