// task: Vector element-wise minimum with a scalar (B[i]=min(A[i], val)) float
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *B, float val, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    B[idx] = min(A[idx], val);
}
