// task: Difference of two sorted long long arrays (A \ B), optimized for L2 cache.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ bool within_bounds(long long idx, const char* bounds) {
    return idx >= 0 && idx <= *(long long*)(bounds + 8); // Modified to include equality
}

// Helper function to perform difference between two sorted arrays
__device__ void diff_arrays(const long long* A, long long A_size, const long long* B, long long B_size, long long* result) {
    int tid = threadIdx.x;
    int gridstride = blockDim.x * gridDim.x;
    long long idx_A = 0;
    long long idx_B = 0;

    for (long long i = tid; i < A_size; i += gridstride) {
        if (idx_A >= A_size || !within_bounds(idx_B, (const char*)B)) break;

        if (A[idx_A] == B[idx_B]) {
            ++idx_A;
            ++idx_B;
        } else if (A[idx_A] < B[idx_B]) {
            result[i / gridstride * blockDim.x + tid] = A[idx_A];
            ++idx_A;
        }
    }

    __syncthreads();
}

// Kernel entry point
extern "C" __global__ void kernel_entry(const long long* A, long long A_size, const long long* B, long long B_size, long long* result) {
    diff_arrays(A, A_size, B, B_size, result);
}
