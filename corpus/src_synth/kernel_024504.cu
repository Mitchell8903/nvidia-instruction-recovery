// task: Compute Sum of Squared Errors (SSE) for double data using cooperative groups.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A pointer to the input array, B pointer to the target array, N size of the arrays
// bounds: N must be a positive integer
// launch: Grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(double* A, double* B, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= N) return;

    extern __shared__ double shared_data[];
    shared_data[tid] = A[gid];
    __syncthreads();

    double error = 0.0;
    for (int i = tid; i < blockDim.x; ++i) {
        error += (shared_data[i] - B[gid]) * (shared_data[i] - B[gid]);
    }
    __syncthreads();

    double sum = 0.0;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += shared_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&error, sum);
    }
}
