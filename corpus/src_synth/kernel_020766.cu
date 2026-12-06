// task: Vector element-wise exponential (C[i]=exp(A[i]))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array; C - output array; N - number of elements
// bounds: N > 0, A and C are valid pointers for at least N elements
// launch: grid-stride loop with threads per block >= 1

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        C[idx] = expf(A[idx]); // Removed atomicAdd, replaced with plain write
    }
}
