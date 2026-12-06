// task: Vector element-wise product (double, C[i]=A[i]*B[i])
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array of doubles, B - input array of doubles, C - output array of doubles
// bounds: A and B must be at least as long as N, C must have space for N elements
// launch: Grid size (1), Block size (N)
extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index <= N) {  // Out-of-bounds write
        C[index] = A[index] * B[index];
    }
}
