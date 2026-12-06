// task: Vector exponential (C[i]=exp(A[i]))
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Injected WAW data race: non-atomic write instead of atomicAdd
        C[idx] = exp(A[idx]);
        C[idx] += 1.0f; // Another unconditional write to the same address
    }
}
