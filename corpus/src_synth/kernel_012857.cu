// task: Vector multiply of double elements (C[i]=A[i]*B[i])
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args: A[input array], B[input array], C[output array], N[size of arrays]
// bounds: 0 <= i < N for all accesses to A, B, C
// launch: block size (Bx) and grid size (Gx) such that Gx * Bx >= N

extern "C" __global__ void kernel_entry(const double* A, const double* B, double* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < N) {
        C[i] = A[i] * B[i];
    }
}
