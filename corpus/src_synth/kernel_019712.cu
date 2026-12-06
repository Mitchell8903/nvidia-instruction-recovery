// task: Decompose Essential Matrix into R and t (double, SVD, _out_of_place_).
// injection_type: safe

#include <cuda_runtime.h>

// args:   M: 6x6 matrix representing the essential matrix
// bounds: M is a 6x6 matrix
// launch: gridDim.x = blockDim.x, gridDim.y = blockDim.y
extern "C" __global__ void kernel_entry(double* M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 36) return;

    double m[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            m[i][j] = M[idx * 6 + j];
        }
    }

    // Perform SVD on M
    double U[6][6], Vt[6][6], W[6];
    // Placeholder for SVD computation (not implemented here)
    // ...

    // Extract R and t from SVD results
    double R[3][3], t[3];
    // Placeholder for extracting R and t from SVD results (not implemented here)
    // ...

    // Store the results back in global memory
    int R_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (R_idx < 9) {
        M[R_idx] = R[R_idx / 3][R_idx % 3];
    }
    int t_idx = blockIdx.z * blockDim.x + threadIdx.x;
    if (t_idx < 3) {
        M[t_idx + 9] = t[t_idx];
    }
}
