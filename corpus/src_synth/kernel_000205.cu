// task: Matrix row-wise sum reduction (vector B[i]=sum(A[i,:])) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, B - output vector, N - number of rows in A and elements in B
// bounds: 0 <= i < N, A is an NxM matrix, B is a length-N vector
// launch: gridDim.x >= ceil(N/256), blockDim.x == 256

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int col = 0; col <= N; ++col) // oob_read: change '<' to '<='
        sum += A[row * N + col];

    __shared__ float shared[256];
    int tid = threadIdx.x;
    shared[tid] = warpReduce(sum);
    __syncthreads();

    if (tid == 0) {
        atomicAdd(&B[row], shared[tid]);
    }
}
