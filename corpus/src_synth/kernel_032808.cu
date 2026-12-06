// task: Sum of complex vectors (C[i]=A[i]+B[i]) (complex<float>, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input vector 1, B - input vector 2, C - output vector
// bounds: N is number of elements in vectors, must be positive
// launch: Launch with gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        __syncthreads(); // Remove this line to introduce a race condition
        C[idx] = A[idx] + B[idx];
    }
}
