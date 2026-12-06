// task: Odd-Even Transposition sort integers with global memory (large N)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to input array, N - number of elements
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int phase = 0; phase < N; phase++) {
        __syncthreads();
        bool isEvenPhase = (phase % 2 == 0);
        bool compareAndSwap = (isEvenPhase ? idx < N - 1 : idx > 0) && ((isEvenPhase ? A[idx] > A[idx + 1] : A[idx - 1] > A[idx]));
        if (compareAndSwap) {
            int temp = isEvenPhase ? A[idx] : A[idx - 1];
            isEvenPhase ? A[idx] : A[idx - 1] = isEvenPhase ? A[idx + 1] : A[idx];
            isEvenPhase ? A[idx + 1] : A[idx] = temp;
        }
    }
}
