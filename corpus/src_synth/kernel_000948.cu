// task: Element-wise logical AND (C[i]=A[i] && B[i]), int.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: N > 0
// launch: N threads in a single block

extern "C" __global__ void kernel_entry(int *A, int *B, int *C, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        C[idx] = A[idx]; // Removed atomic guard and replaced with plain write
    }
}
