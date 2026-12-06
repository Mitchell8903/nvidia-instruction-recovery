// task: Compute vibrational frequencies from Hessian matrix (mass-weighted second derivatives), double precision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   hessian: pointer to the mass-weighted Hessian matrix, size [n_atoms * n_atoms]
// bounds: n_atoms is a positive integer
// launch: at least n_atoms threads in a single block

__device__ double determinant2x2(double a11, double a12, double a21, double a22) {
    return a11 * a22 - a12 * a21;
}

extern "C" __global__ void kernel_entry(const double* hessian, double* frequencies, int n_atoms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_atoms) return;

    double det_A, det_B, det_C, det_D;
    det_A = determinant2x2(hessian[idx * n_atoms + idx], hessian[(idx + 1) * n_atoms + (idx + 1)],
                           hessian[(idx + 1) * n_atoms + idx], hessian[idx * n_atoms + (idx + 1)]);
    det_B = determinant2x2(hessian[(idx + 1) * n_atoms + idx], hessian[(idx + 2) * n_atoms + (idx + 2)],
                           hessian[(idx + 2) * n_atoms + idx], hessian[idx * n_atoms + (idx + 2)]);
    det_C = determinant2x2(hessian[(idx + 1) * n_atoms + idx], hessian[(idx + 3) * n_atoms + (idx + 3)],
                           hessian[(idx + 3) * n_atoms + idx], hessian[idx * n_atoms + (idx + 3)]);
    det_D = determinant2x2(hessian[(idx + 1) * n_atoms + idx], hessian[(idx + 4) * n_atoms + (idx + 4)],
                           hessian[(idx + 4) * n_atoms + idx], hessian[idx * n_atoms + (idx + 4)]);

    frequencies[idx] = det_A; // Removed the non-atomic write that introduces a WAW race
}
