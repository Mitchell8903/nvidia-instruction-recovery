// task: Matrix column-wise sum of squares reduction (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix in global memory; N - number of rows; M - number of columns
// bounds: N > 0, M > 0
// launch: <<<N/256 + 1, 256>>> for grid-stride loop safety

extern "C" __global__ void kernel_entry(float* A, float* sums, int N, int M) {
    extern __shared__ float shared_sum[];
    int idx = threadIdx.x;
    shared_sum[idx] = 0.0f;

    long long global_idx = (blockIdx.x * blockDim.x + threadIdx.x) * M;
    for (; global_idx < static_cast<long long>(N) * M; global_idx += blockDim.x) {
        int row = global_idx / M;
        int col = global_idx % M;
        if (row >= N || col >= M) continue;
        shared_sum[idx] += A[global_idx] * A[global_idx + 1]; // oob read
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_sum[idx] += shared_sum[idx + s];
        }
        __syncthreads();
    }

    if (idx == 0) {
        sums[blockIdx.x] = shared_sum[0];
    }
}
