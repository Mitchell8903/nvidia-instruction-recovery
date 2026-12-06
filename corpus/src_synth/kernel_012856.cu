// task: Vector add of int32 elements (C[i]=A[i]+B[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Inject WAW data race by replacing atomicAdd with a plain write
    // and removing the guard that serializes writes from multiple threads to one slot.
    C[idx] = A[idx];  // Non-atomic write instead of atomicAdd
    C[idx] += B[idx];  // Directly modify C[idx] without using an intermediate variable
}
