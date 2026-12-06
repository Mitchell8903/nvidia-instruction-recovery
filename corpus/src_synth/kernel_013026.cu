// task: Element-wise cube (C[i]=A[i]*A[i]*A[i]) for float vector
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Injected WAW data race: removed atomicAdd and replaced with a plain write
    C[idx] = A[idx] * A[idx] * A[idx]; // Removed atomicAdd
}
