// task: Vector ceil (C[i]=ceil(A[i]))
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* A, char* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = static_cast<char>(ceilf(static_cast<float>(A[idx]))); // Removed __syncthreads()
}
