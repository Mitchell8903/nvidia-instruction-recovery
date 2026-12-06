// task: Reduction for sum of elements where `A[i] > B[i]` for two float arrays
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(N)) {
        if (A[idx] > B[idx]) {
            C[idx] = A[idx];
        } else {
            C[idx] = 0.0f;
        }
    }
}
