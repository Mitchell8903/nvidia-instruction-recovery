// task: Batched matrix multiply (C=A*B) for float32, output written to texture memory
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float multiply_add(float a, float b, float c) {
    return a * b + c;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int widthA, int heightA, int widthB) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < heightA && col < widthB) {
        float cValue = 0.0f;
        for (int k = 0; k < widthA; ++k) {
            long long aIndex = row * widthA + k;
            long long bIndex = k * widthB + col;
            cValue = multiply_add(A[aIndex], B[bIndex], cValue);
        }
        // Removed __syncthreads()
        C[row * widthB + col] = cValue;  // WAR: Write before read
    }
}
