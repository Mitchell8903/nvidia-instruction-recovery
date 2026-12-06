// task: Batched computation of N 3x3 matrix inverses using adjugate (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_matrices: pointer to batch of 3x3 matrices in row-major order, output_inverses: pointer to store batch of inverted matrices in row-major order, batch_size: number of matrices in the batch
// bounds: each matrix is 3x3 and stored in row-major order, output_inverses has enough space for batch_size matrices
// launch: grid size (1, 1), block size (1, 1)
extern "C" __global__ void kernel_entry(const double* input_matrices, double* output_inverses, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const double* mat = &input_matrices[idx * 9];
    double det = mat[0] * (mat[4] * mat[8] - mat[5] * mat[7]) -
                mat[1] * (mat[3] * mat[8] - mat[5] * mat[6]) +
                mat[2] * (mat[3] * mat[7] - mat[4] * mat[6]);

    if (det == 0) {
        // Singular matrix, set output to zero
        for (int i = 0; i < 9; ++i) {
            output_inverses[idx * 9 + i] = 0;
        }
    } else {
        double inv_det = 1.0 / det;
        output_inverses[idx * 9 + 0] = (mat[4] * mat[8] - mat[5] * mat[7]) * inv_det;
        output_inverses[idx * 9 + 1] = -(mat[3] * mat[8] - mat[5] * mat[6]) * inv_det;
        output_inverses[idx * 9 + 2] = (mat[3] * mat[7] - mat[4] * mat[6]) * inv_det;
        output_inverses[idx * 9 + 3] = -(mat[1] * mat[8] - mat[2] * mat[7]) * inv_det;
        output_inverses[idx * 9 + 4] = (mat[0] * mat[8] - mat[2] * mat[6]) * inv_det;
        output_inverses[idx * 9 + 5] = -(mat[0] * mat[7] - mat[1] * mat[6]) * inv_det;
        output_inverses[idx * 9 + 6] = (mat[1] * mat[5] - mat[2] * mat[4]) * inv_det;
        output_inverses[idx * 9 + 7] = -(mat[0] * mat[5] - mat[2] * mat[3]) * inv_det;
        output_inverses[idx * 9 + 8] = (mat[0] * mat[4] - mat[1] * mat[3]) * inv_det;
    }
}
