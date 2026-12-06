// task: Compute eigenvalues of local Jacobian matrix (double, for stability analysis, 3x3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A[9]: input 3x3 double Jacobian matrix in row-major order
// bounds: A is always a valid 3x3 matrix
// launch: Any positive grid/block size

extern "C" __global__ void kernel_entry(const double *A, double *eigenvalues) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Local copy of the Jacobian matrix for the current thread
    double a00, a01, a02, a10, a11, a12, a20, a21, a22;
    if (idx < 9) {
        a00 = A[idx]; ++idx;
        a01 = A[idx]; ++idx;
        a02 = A[idx]; ++idx;
        a10 = A[idx]; ++idx;
        a11 = A[idx]; ++idx;
        a12 = A[idx]; ++idx;
        a20 = A[idx]; ++idx;
        a21 = A[idx]; ++idx;
        a22 = A[idx];
    }
    
    // Compute the characteristic polynomial coefficients
    double detA = a00 * (a11 * a22 - a12 * a21) -
                  a01 * (a10 * a22 - a12 * a20) +
                  a02 * (a10 * a21 - a11 * a20);
    double trA = a00 + a11 + a22;

    // Compute the eigenvalues using the characteristic polynomial
    double q = 0.5 * (trA * trA - 3.0 * detA);
    double r = -q * q * q / 27.0 + (trA * q - 9.0 * detA) / 6.0;
    if (fabs(r) < 1e-15) r = 0.0; // Avoid numerical instability
    double s = r < 0 ? exp(acos(r / fabs(r)) / 3.0) : 0.0;
    double t = -q / (3.0 * s);
    double u = acos((t + sqrt(t * t + q * q)) / 2.0);
    double v = -sqrt(3.0) * sin(u / 3.0);

    eigenvalues[idx] = trA / 3.0 + s * (cos(u / 3.0) + v); // Race condition here
}
