// task: Vector fill with sequence (A[i]=i)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void unsafe_fill(char* A, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < N) {
        A[idx] = static_cast<char>(idx); // Removed the conditional check
    }
}

extern "C" __global__ void kernel_entry(char* A, int N) {
    unsafe_fill(A, N);
}
