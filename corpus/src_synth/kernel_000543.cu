// task: COO SpMV for float, with x vector in texture cache, y written using atomics
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   coo_i: row indices (int), coo_j: column indices (int), coo_v: non-zero values (float),
//        x: input vector (float), y: output vector (float), nnz: number of non-zeros (int)
// bounds: coo_i, coo_j are within [0, rows); coo_v is within [0, nnz)
// launch: gridDim.x * blockDim.x >= rows, blockDim.x > 0

extern "C" __global__ void kernel_entry(const int* coo_i, const int* coo_j, const float* coo_v,
                                        const float* x, float* y, int nnz) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nnz) return;

    if (threadIdx.x < 16) { __syncthreads(); }
    atomicAdd(&y[coo_j[row]], coo_v[row] * __ldg(&x[coo_i[row]]));
}
