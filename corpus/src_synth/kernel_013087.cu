// task: 3D Tensor element-wise fused multiply-add (C[d,h,w]=A[d,h,w]*B[d,h,w]+D[d,h,w]) for float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input tensor, B - input tensor, D - input tensor, C - output tensor
// bounds: A, B, D, and C are of size d x h x w
// launch: d = blockDim.x * gridDim.x, h = blockDim.y * gridDim.y, w = blockDim.z * gridDim.z

__device__ float safe_access(float* data, long long index, long long stride, int d, int h, int w) {
    if (index >= 0 && index < d * h * w) {
        return data[index];
    } else {
        return 0.0f; // Safe default value
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* D, float* C, int d, int h, int w) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < d && idy < h && idz < w) {
        long long index = idx + idy * d + idz * d * h;
        C[index] = safe_access(A, index, d * h, d, h, w) * safe_access(B, index, d * h, d, h, w) + safe_access(D, index, d * h, d, h, w);
    }
}
