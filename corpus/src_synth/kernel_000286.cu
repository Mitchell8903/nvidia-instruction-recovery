// task: Vector element-wise bitwise AND (C[i]=A[i]&B[i]) int
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input vector A of integers, B - input vector B of integers, C - output vector C of integers, N - number of elements
// bounds: N > 0
// launch: grid-stride loop with threads per block = power of 2 <= 512, blocks per grid >= (N + 511) / 512

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[idx] = A[idx] & B[idx];
    }
}
