// task: Vector add (C[i]=A[i]+B[i]) long long
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A[long long]: Input array 1
//        B[long long]: Input array 2
//        C[long long]: Output array
// bounds: N > 0, gridDim.x * blockDim.x >= N
// launch: Grid-stride loop over elements

__device__ __forceinline__ long long safe_add(long long a, long long b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const long long* A, const long long* B, long long* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    for (int i = idx; i < N; i += gridDim.x * blockDim.x) {
        // Remove this __syncthreads() to introduce a race
        // __syncthreads();
        C[i] = safe_add(A[i], B[i]);
    }
}
