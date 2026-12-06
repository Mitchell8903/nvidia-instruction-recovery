// task: Search `float` array for first element that matches `A[i] = A[i/2] * A[i/3]` (recursive search pattern)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input float array, N - size of the array
// bounds: 0 <= i < N, N is a power of two
// launch: Grid size is (N+511)/512, block size is 512

__device__ float computeA(int i, const float* A) {
    return A[i/2] * A[i/3];
}

extern "C" __global__ void kernel_entry(const float* A, int N, float* result) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = computeA(idx, A);
    if (val == A[idx]) {
        atomicMin((unsigned long long*)result, (unsigned long long)idx); // OOB write here
    }
}
