// task: Vector element-wise erf (B[i]=erf(A[i])) float
// injection_type: waw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float a = A[idx];
    float b = erf(a);
    B[idx] = b;  // Remove the if condition
}
