// task: Vector element-wise division (C[i]=A[i]/B[i]) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = A[idx] / B[idx]; // Race condition here: read before write
}
