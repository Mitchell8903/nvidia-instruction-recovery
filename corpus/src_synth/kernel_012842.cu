// task: Vector copy (C[i]=A[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Injected WAW data race: removed atomicAdd and replaced with non-atomic write
        C[idx] = A[idx];  // Remove the atomic operation to create a race condition
    }
}
