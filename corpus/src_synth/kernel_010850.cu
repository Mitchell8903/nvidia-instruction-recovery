// task: Calculate CVA for a portfolio of trades (double, sum over counterparties, Monte Carlo)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* trades, double* cva, int num_trades, int num_cpty, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_trades * num_cpty) return;

    int cpty_idx = idx / num_trades;
    int trade_idx = idx % num_trades;

    __shared__ double cva_sh[128];
    cva_sh[threadIdx.x] = 0.0;
    __syncthreads();

    if (idx < num_trades * num_cpty) {
        // Out-of-bounds read here
        cva_sh[threadIdx.x] = trades[idx + 1]; // Shifted index by +1
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            cva_sh[threadIdx.x] += cva_sh[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        cva[cpty_idx * stride + trade_idx] = cva_sh[0];
    }
}
