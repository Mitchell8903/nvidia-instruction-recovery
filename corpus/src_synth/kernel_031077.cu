// task: Vector add (C[i]=A[i]+B[i]) for seismic traces, single precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    // Introduce WAW data race by removing atomicAdd
    C[idx] = A[idx] + B[idx];  // Non-atomic write instead of atomicAdd
}
