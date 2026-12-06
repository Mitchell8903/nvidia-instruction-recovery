// task: Union of two sorted double arrays, with strict floating point comparison.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int Na, int Nb) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Na + Nb) return;

    double a = 0.0, b = 0.0;
    if (idx < Na) a = A[idx];
    if (idx < Nb) b = B[idx];

    if (a <= b) {
        C[idx] = a;
        if (idx < Na) { // Introduce barrier divergence
            __syncthreads(); 
            A[idx] = 1.0; // mark as used
        }
    } else {
        C[idx] = b;
        if (idx < Nb) { // Introduce barrier divergence
            __syncthreads(); 
            B[idx] = 2.0; // mark as used
        }
    }
}
