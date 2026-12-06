// task: Vector add (C[i]=A[i]+B[i]) with thread-local caching float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float cached_add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(N)) {
        return;
    }
    C[index] = A[index]; // WAW data race: multiple threads write to the same address without coordination
}
