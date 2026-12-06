// task: Sparse tensor-vector multiply (3D COO, float, y=T*x, with `__shfl_up_sync` for partial sums)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input vector of size n, y - output vector of size m, cooI - row indices, cooJ - column indices, cooV - values, nnz - number of non-zero elements in the sparse tensor
// bounds: 0 <= i < n, 0 <= j < m, 0 <= k < nnz, cooI[k] < m, cooJ[k] < n
// launch: gridDim.x * blockDim.x >= m, blockDim.y = n

__device__ float reduce(float val) {
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        val += __shfl_up_sync(0xFFFFFFFF, val, s);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* x, float* y, const int* cooI, const int* cooJ, const float* cooV, int n, int m, int nnz) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.y * blockDim.y + threadIdx.y;
    if (bid >= m) return;

    float sum = 0.0f;
    for (int k = bid; k < nnz; k += blockDim.y * gridDim.y) {
        if (cooI[k] == bid) {
            sum += cooV[k] * x[cooJ[k]];
        }
    }

    __shared__ float sdata[256];
    int i = tid;
    while (i < 256 && i < blockDim.x) {
        sdata[i] = (tid + i < blockDim.x) ? sum : 0.0f;
        __syncthreads();
        sdata[tid] += reduce(sdata[i]);
        __syncthreads();
        if (tid == 0) y[bid] = sdata[0];
    }
}
