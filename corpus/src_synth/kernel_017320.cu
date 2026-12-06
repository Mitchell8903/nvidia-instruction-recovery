// task: Compute matrix-vector product (float3x3 matrix, float3 vector, float3 result)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dotProduct(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

extern "C" __global__ void kernel_entry(float* matrix, float* vector, float* result) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < 3) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        float3 matRow = {matrix[row], matrix[3 + row], matrix[6 + row]};
        float3 vecCol = {vector[0], vector[1], vector[2]};
        result[row] = dotProduct(matRow, vecCol);
    }
}
