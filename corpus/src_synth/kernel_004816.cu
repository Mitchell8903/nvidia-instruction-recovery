// task: Linear search `int` array in a fixed-size segment per thread block
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input int array; N - number of elements in A; x - target value to search for; result - output boolean indicating if x is found
// bounds: 0 <= N <= 1024; 0 <= x < 2^31
// launch: N threads per block, one block

extern "C" __global__ void kernel_entry(int* A, int N, int x, bool* result) {
    __shared__ int shared_A[1];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        shared_A[0] = A[idx];
        
        // Inject barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        
        if (shared_A[0] == x) {
            result[blockIdx.x] = true;
        } else {
            result[blockIdx.x] = false;
        }
    } else {
        result[blockIdx.x] = false;
    }
}
