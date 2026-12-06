// task: FEM 3D element Jacobian determinant calculation (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x, y, z - global memory pointers to node coordinates of an element
// bounds: x[0..8], y[0..8], z[0..8] are valid and accessible
// launch: grid size must be 1x1x1; block size must be 3x3x3

__device__ double det(double a11, double a12, double a13,
                       double a21, double a22, double a23,
                       double a31, double a32, double a33) {
    return a11 * (a22 * a33 - a23 * a32) -
           a12 * (a21 * a33 - a23 * a31) +
           a13 * (a21 * a32 - a22 * a31);
}

extern "C" __global__ void kernel_entry(double* x, double* y, double* z, double* jacobian) {
    const int idx = threadIdx.x;
    if (idx >= 8) return;

    const int i = idx / 3;
    const int j = idx % 3;

    // Initialize shared memory
    __shared__ double s_x[9], s_y[9], s_z[9];
    s_x[idx] = x[i * 3 + j];
    s_y[idx] = y[i * 3 + j];
    s_z[idx] = z[i * 3 + j];
    __syncthreads();

    // Compute Jacobian matrix elements
    double J[3][3];
    for (int k = 0; k < 3; ++k) {
        J[k][0] = s_x[(i+1)%3*3 + j] - s_x[i*3 + j]; // OOB read here
        J[k][1] = s_y[(i+1)%3*3 + j] - s_y[i*3 + j];
        J[k][2] = s_z[(i+1)%3*3 + j] - s_z[i*3 + j];
    }

    // Compute determinant
    double detJ = det(J[0][0], J[0][1], J[0][2],
                      J[1][0], J[1][1], J[1][2],
                      J[2][0], J[2][1], J[2][2]);

    // Store result
    jacobian[i] = detJ;
}
