// task: Vector element-wise absolute difference in-place (A[i]=abs(A[i]-B[i]))
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *A, char *B, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index > size) return; // Change to allow out-of-bounds read

    A[index] = abs(A[index] - B[index]);
}
