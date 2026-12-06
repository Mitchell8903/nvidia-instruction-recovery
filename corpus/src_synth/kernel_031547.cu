// task: Dense 2x2 matrix inversion (for P-Q coupled elements, double)
// injection_type: safe

#include <cuda_runtime.h>

__device__ double determinant(double a, double b, double c, double d) {
    return a * d - b * c;
}

extern "C" __global__ void kernel_entry(double* input, double* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N * N) {
        double* mat = &input[idx * 4];
        double det = determinant(mat[0], mat[1], mat[2], mat[3]);
        
        if (det != 0.0) {
            output[idx * 4] =  mat[3] / det;
            output[idx * 4 + 1] = -mat[1] / det;
            output[idx * 4 + 2] = -mat[2] / det;
            output[idx * 4 + 3] =  mat[0] / det;
        } else {
            // Handle singular matrix, e.g., set to zero or leave unchanged
            output[idx * 4] = 0.0;
            output[idx * 4 + 1] = 0.0;
            output[idx * 4 + 2] = 0.0;
            output[idx * 4 + 3] = 0.0;
        }
    }
}
