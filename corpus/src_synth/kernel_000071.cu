// task: Vector Clamp (B[i]=Clamp(A[i], min_val, max_val)) float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float clamp(float val, float min_val, float max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

extern "C" __global__ void kernel_entry(float* A, float* B, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Bounds check removed
    B[idx] = clamp(A[idx], min_val, max_val);
}
