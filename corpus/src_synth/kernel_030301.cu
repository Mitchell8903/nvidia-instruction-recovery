// task: FEM assemble local stiffness matrix for 3D tetrahedron (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A[4x4]: input matrix, B[12x4]: input vectors, C[4x4]: output matrix
// bounds: Each row of B must be a valid vector in 3D space.
// launch: Grid size is (n+3)/4 * 4, block size is 4x16.

__device__ float dot(float* a, float* b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16) return;

    int rowA = idx / 4;
    int colA = idx % 4;

    if (rowA >= 4 || colA >= 4) return;

    float sum = 0.0f;

    for (int i = 0; i <= 3; ++i) { // Change from < to <=
        float* B1 = &B[rowA * 12 + i * 4];
        float* B2 = &B[colA * 12 + i * 4];
        sum += dot(B1, B2);
    }

    C[rowA * 4 + colA] = sum;
}
