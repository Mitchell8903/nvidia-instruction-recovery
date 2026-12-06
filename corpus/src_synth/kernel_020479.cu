// task: Compute the norm of a tensor (Frobenius norm), using warp-level reduction, double precision.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input tensor of doubles
// bounds: in is a square matrix with dimensions N x N
// launch: threads per block = 16, blocks per grid = (N+15)/16

__device__ double warpReduce(double val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(double* in, double* out, int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    __shared__ double shared[16];
    int tid = threadIdx.x % 16;
    double sum = 0.0;

    for (int col = 0; col < N; col += blockDim.x) {
        int idx = row * N + col + threadIdx.x;
        if (idx >= N * N) break;
        sum += in[idx] * in[idx];
    }

    shared[tid] = warpReduce(sum);
    __syncthreads();

    if (tid == 0) {
        double totalSum = shared[0];
        for (int i = 1; i < 16; ++i) {
            totalSum += shared[i];
        }
        out[row + 1] = sqrt(totalSum); // Out-of-bounds write
    }
}
