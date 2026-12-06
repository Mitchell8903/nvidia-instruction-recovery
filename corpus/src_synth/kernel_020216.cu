// task: Transform reciprocal lattice vectors to real space (float, matrix inverse)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - 3x3 reciprocal lattice vectors as a float pointer (9 floats)
// bounds: A is always a valid 3x3 float matrix
// launch: Kernel should be launched with at least one block and each thread handles one element

extern "C" __global__ void kernel_entry(float* out, const float* A) {
    int i = threadIdx.x;
    int j = blockIdx.x;

    if (i < 9 && j == 0) {
        // Define a small number to avoid division by zero
        const float EPSILON = 1e-6f;
        
        // Extract the 3x3 matrix elements
        float a11 = A[0], a12 = A[1], a13 = A[2];
        float a21 = A[3], a22 = A[4], a23 = A[5];
        float a31 = A[6], a32 = A[7], a33 = A[8];

        // Compute the determinant of the matrix
        float det = a11 * (a22 * a33 - a23 * a32) -
                    a12 * (a21 * a33 - a23 * a31) +
                    a13 * (a21 * a32 - a22 * a31);

        // Check if determinant is zero
        if (fabs(det) < EPSILON) {
            out[i] = 0.0f; // Avoid division by zero by setting output to zero
        } else {
            // Compute the inverse matrix elements using Cramer's rule
            float inv_det = 1.0f / det;
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            out[i] = inv_det * (a22 * a33 - a23 * a32); // Element at (i, j)
        }
    }
}
