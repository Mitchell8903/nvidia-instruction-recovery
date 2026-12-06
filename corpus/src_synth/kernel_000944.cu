// task: Element-wise multiply (C[i]=A[i]*B[i]), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A[0:N-1] - input array 1, B[0:N-1] - input array 2, C[0:N-1] - output array
// bounds: N > 0
// launch: threads per block <= 256

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] * B[idx];  // Removed atomicAdd
        C[idx] += 1.0f;             // Introduced non-atomic write
    }
}
