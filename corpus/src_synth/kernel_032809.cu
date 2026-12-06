// task: Sum of complex vectors (C[i]=A[i]+B[i]) (complex<double>, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *A, double *B, double *C, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    C[idx] = A[idx]; // Non-atomic write instead of atomicAdd
}
