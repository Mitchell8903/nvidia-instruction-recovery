// task: Compute the determinant of a 3x3 matrix (float3x3 matrix, double precision)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A[9]: Input 3x3 float matrix in row-major order
// bounds: None
// launch: Grid stride loop with explicit bounds checks

__device__ float determinant(float a, float b, float c, float d, float e, float f, float g, float h, float i) {
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

extern "C" __global__ void kernel_entry(float* A, float* result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 9) {
        float det = determinant(A[0], A[1], A[2],
                                 A[3], A[4], A[5],
                                 A[6], A[7], A[8]);
        result[idx] = det; // Removed __syncthreads() here
    }
}
