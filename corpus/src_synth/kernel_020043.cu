// task: Compute atomic polarizabilities from electric field response (double, matrix inverse).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   r: double*, input electric field response matrix
// bounds: r is a 3x3 matrix in global memory, accessible to all threads
// launch: 1 block of 9 threads (3x3 grid)

extern "C" __global__ void kernel_entry(double* r) {
    int x = threadIdx.x % 3;
    int y = threadIdx.x / 3;

    double a[3][3] = {{r[0], r[1], r[2]},
                      {r[3], r[4], r[5]},
                      {r[6], r[7], r[8]}};

    // Compute the determinant of the matrix
    double det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);

    // Compute the inverse of the matrix
    if (det == 0) {
        return; // Singular matrix, no valid inverse
    }

    double inv_det = 1.0 / det;
    double inv_a[3][3] = {{(a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv_det,
                            -(a[0][1] * a[2][2] - a[0][2] * a[2][1]) * inv_det,
                             (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_det},
                           {-(a[1][0] * a[2][2] - a[1][2] * a[2][0]) * inv_det,
                            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_det,
                           -(a[0][0] * a[1][2] - a[0][2] * a[1][0]) * inv_det},
                           {(a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv_det,
                            -(a[0][0] * a[2][1] - a[0][1] * a[2][0]) * inv_det,
                             (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_det}};

    // Store the inverse matrix in global memory
    r[0] = inv_a[0][0];
    r[1] = inv_a[0][1];
    r[2] = inv_a[0][2];
    r[3] = inv_a[1][0];
    r[4] = inv_a[1][1];
    r[5] = inv_a[1][2];
    r[6] = inv_a[2][0];
    r[7] = inv_a[2][1];
    r[8] = inv_a[2][2];
}
