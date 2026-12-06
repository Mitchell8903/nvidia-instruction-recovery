// task: Vector cast float to int32 (C[i]=(int)A[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args: A - input float array, C - output int32 array, N - number of elements
// bounds: 0 <= i < N
// launch: (N/256 + 1) x 1 x 1 blocks, 256 threads per block

extern "C" __global__ void kernel_entry(float* A, int* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = static_cast<int>(A[idx]); // Removed atomicity
        C[idx] += 1; // Introduced another write to the same memory address without coordination
    }
}
