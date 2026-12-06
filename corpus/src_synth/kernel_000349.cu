// task: Vector element-wise erfc (B[i]=erfc(A[i])) float
// injection_type: waw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    B[idx] = erfc(A[idx]);  // Remove the if (threadIdx.x == 0) guard
}
