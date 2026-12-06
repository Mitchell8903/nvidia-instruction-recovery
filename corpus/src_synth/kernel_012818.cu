// task: Vector ReLU activation (C[i]=max(0,A[i]))
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input vector, C: output vector
// bounds: none
// launch: [A] and [C] must have same length
extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = 0.0f; // Remove atomicMax and replace with plain write
}
