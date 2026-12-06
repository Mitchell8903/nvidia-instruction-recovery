// task: Invert a 3x3 matrix for implicit solver (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input 3x3 matrix, B - output inverted matrix, det - determinant of A
// bounds: A is 3x3 and B is 3x3
// launch: grid stride loop with dim3(1, 1, 1), block size 3x3
extern "C" __global__ void kernel_entry(float* A, float* B) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 9) {
        __shared__ float sA[9];
        sA[idx] = A[idx];
        __syncthreads();

        int row = idx / 3;
        int col = idx % 3;

        // Compute the determinant
        float det = 
            sA[0] * (sA[4] * sA[8] - sA[5] * sA[7]) -
            sA[1] * (sA[3] * sA[8] - sA[5] * sA[6]) +
            sA[2] * (sA[3] * sA[7] - sA[4] * sA[6]);

        // Compute the inverse
        float invDet = 1.0f / det;
        B[idx] = invDet * (
            (row == 0 && col == 0) ? (sA[4] * sA[8] - sA[5] * sA[7]) :
            (row == 0 && col == 1) ? -(sA[3] * sA[8] - sA[5] * sA[6]) :
            (row == 0 && col == 2) ? (sA[3] * sA[7] - sA[4] * sA[6]) :
            (row == 1 && col == 0) ? -(sA[1] * sA[8] - sA[2] * sA[7]) :
            (row == 1 && col == 1) ? (sA[0] * sA[8] - sA[2] * sA[6]) :
            (row == 1 && col == 2) ? -(sA[0] * sA[7] - sA[1] * sA[6]) :
            (row == 2 && col == 0) ? (sA[1] * sA[5] - sA[2] * sA[4]) :
            (row == 2 && col == 1) ? -(sA[0] * sA[5] - sA[2] * sA[3]) :
                                     (sA[0] * sA[4] - sA[1] * sA[3])
        );
    }
}
