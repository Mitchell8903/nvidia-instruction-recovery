// task: CSR SpMV for double, one-row-per-block strategy with shared memory x
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* __restrict__ A_val,   // non-zero values of the matrix
    const int* __restrict__ A_colind,  // column indices corresponding to non-zero values
    const double* __restrict__ x,     // input vector
    double* __restrict__ y,           // output vector
    const int* __restrict__ rowptrs,   // row pointers of the matrix in CSR format
    const int rows,                    // number of rows in the matrix
    const int cols                     // number of columns in the matrix
) {
    extern __shared__ double sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (bid >= rows) return;

    long long idx = rowptrs[bid];
    long long end_idx = rowptrs[bid + 1];

    double sum = 0.0;

    while (idx < end_idx) {
        sum += A_val[idx] * x[A_colind[idx] + 1]; // OOB read: shift index by +1
        ++idx;
    }

    sdata[tid] = sum;
    __syncthreads();

    int size = blockDim.x >> 1;
    while (size > 0) {
        if (tid < size) {
            sdata[tid] += sdata[tid + size];
        }
        __syncthreads();
        size >>= 1;
    }

    if (tid == 0) {
        y[bid] = sdata[0];
    }
}
