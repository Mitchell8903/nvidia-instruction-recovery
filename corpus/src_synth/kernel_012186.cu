// task: Intersection of two sorted `unsigned long long` arrays using warp primitives.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ unsigned long long* advance(unsigned long long* ptr, int stride) {
    return ptr + __umul24(stride, __ballot_sync(0xFFFFFFFF, 1));
}

extern "C" __global__ void kernel_entry(
    const unsigned long long* A,
    const unsigned long long* B,
    unsigned long long* result,
    int sizeA,
    int sizeB
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeA) return;

    unsigned long long a = A[idx];
    __shared__ unsigned long long b_shared[32];
    int tid = threadIdx.x % 32;
    b_shared[tid] = B[idx / 32 * blockDim.x + tid]; // Original line
    __syncthreads();

    int i = 0;
    while (i <= sizeB) { // Modified line: change < to <=
        if (a == b_shared[i]) {
            result[idx] = a;
            return;
        } else if (a > b_shared[i]) {
            i++;
        } else {
            break;
        }
    }

    result[idx] = 0xFFFFFFFFFFFFFFFFULL;
}
