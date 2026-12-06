// task: Build a custom Hamiltonian matrix from operator products (complex<double>, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to the first complex number array, B - pointer to the second complex number array,
//         C - pointer to the output array, N - size of the arrays
// bounds: 0 <= i < N
// launch: gridDim.x * blockDim.x >= N

__device__ __forceinline__ void multiplyAndStore(const double* A, const double* B, double* C, int idx) {
    C[idx] = A[idx] * B[idx];
}

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) {  // Out-of-bounds write vulnerability
        multiplyAndStore(A, B, C, idx);
    }
}
