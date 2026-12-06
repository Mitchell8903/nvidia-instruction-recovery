// task: Compute row-wise maximum of sparse matrix (CSR, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_d: input CSR matrix data (float*), IA_d: input CSR row pointers (int*), JA_d: input CSR column indices (int*), M: number of rows, N: number of columns
// bounds: M > 0, N > 0, IA_d[M+1] is valid, JA_d[IA_d[M]] is valid, A_d values are non-negative
// launch: <M blocks with 1 thread per block>

__device__ float atomicMax(float* address, float value) {
    unsigned int *address_as_ui = (unsigned int*)address;
    unsigned int old = *address_as_ui, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ui, assumed, __float_as_uint(value > __uint_as_float(assumed) ? value : __uint_as_float(assumed)));
    } while (assumed != old);
    return __uint_as_float(old);
}

extern "C" __global__ void kernel_entry(float* A_d, int* IA_d, int* JA_d, float* maxs_d, int M) {
    int row = blockIdx.x;
    if (row >= M) return;

    float max_val = -1.0f;
    for (int jj = IA_d[row]; jj < IA_d[row + 1]; ++jj) {
        int col = JA_d[jj];
        float val = A_d[jj];
        if (val > max_val) {
            max_val = val;
        }
    }

    atomicMax(&maxs_d[row], max_val);
}
