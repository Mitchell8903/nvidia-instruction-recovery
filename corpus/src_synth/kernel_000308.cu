// task: Vector element-wise product using texture memory for A (C[i]=A[i]*B[i]) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A pointer to input vector A, B pointer to input vector B, C pointer to output vector C, size of vectors N
// bounds: N is a positive integer
// launch: At least 1 block with at least 1 thread

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = tid + bid * stride; i < static_cast<long long>(N); i += stride) {
        C[i] = A[i];  // Plain non-atomic write instead of atomicAdd
    }
}
