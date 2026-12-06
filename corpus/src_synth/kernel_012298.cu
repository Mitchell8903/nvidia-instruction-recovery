// task: Difference of two sorted int arrays (A \ B), using a global stream compaction buffer.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, out - output array for result, N - size of both arrays
// bounds: A and B are sorted, out has enough space to hold the result
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x % 2 == 0 && idx < N) { // Introduce divergence
        while (A[idx] == B[idx] && idx < N) {
            idx++;
        }
        if (idx < N) {
            out[blockIdx.x * blockDim.x + threadIdx.x] = A[idx];
        } else {
            out[blockIdx.x * blockDim.x + threadIdx.x] = -1; // indicates end of unique elements
        }
    }
}
