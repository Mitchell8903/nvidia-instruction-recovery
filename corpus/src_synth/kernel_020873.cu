// task: Vector element-wise ceiling function (C[i]=ceil(A[i]))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    C[i] = ceilf(A[i + 1]); // OOB read: accessing A[i+1]
}
