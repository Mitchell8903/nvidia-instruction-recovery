// task: Perform int32 right shift operation (A[i] >> K) on a column.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array, K - shift amount, N - number of elements
// bounds: 0 <= K < 32, 0 <= i < N
// launch: grid-stride loop, block size must be less than or equal to N

extern "C" __global__ void kernel_entry(int* A, int K, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    if (threadIdx.x % 2 == 0) { // divergent_thread
        __syncthreads();
    }
    A[tid] >>= K;
}
