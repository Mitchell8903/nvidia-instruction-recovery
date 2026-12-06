// task: Intersection of two fixed-size int arrays using `__popc` for counts in bitmask.
// injection_type: safe

// args:   A[] - first array of integers, B[] - second array of integers
// bounds: Both arrays have size N, 1 <= N <= 2^31 - 1
// launch: Grid-stride loop with dynamic shared memory for bit count storage

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* output) {
    const int N = blockDim.x * gridDim.x;
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    extern __shared__ unsigned long long bitcounts[];
    if (tid < 32) {
        bitcounts[tid] = 0;
    }
    __syncthreads();

    // Perform intersection using popc and atomicAdd
    if (idx < N) {
        int a = A[idx];
        int b = B[idx];
        unsigned long long mask = 1ULL << idx;
        if ((a & b) != 0) {
            atomicAdd(&bitcounts[tid], mask);
        }
    }

    __syncthreads();

    // Sum up bit counts in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            bitcounts[tid] += bitcounts[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (tid == 0) {
        output[blockIdx.x] = __popc(bitcounts[0]);
    }
}
