// task: Update Kohn-Sham orbitals with Gram-Schmidt orthogonalization (double, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   orbitals: pointer to double precision orbitals array
// bounds: orbitals is a 2D array of shape (n_orbitals x n_basis)
// launch: gridDim.x * blockDim.x must be at least n_orbitals
extern "C" __global__ void kernel_entry(double* orbitals, int n_orbitals, int n_basis) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_orbitals) return;

    for (int j = 0; j < index; ++j) {
        double dot_product = 0.0;
        for (int i = 0; i < n_basis; ++i) {
            dot_product += orbitals[index * n_basis + i] * orbitals[j * n_basis + i];
        }

        for (int i = 0; i < n_basis; ++i) {
            orbitals[index * n_basis + i] -= dot_product * orbitals[j * n_basis + i];
        }
    }

    __syncthreads();

    double norm = 0.0;
    for (int i = 0; i < n_basis; ++i) {
        norm += orbitals[index * n_basis + i] * orbitals[index * n_basis + i];
    }

    if (norm > 0.0) {
        norm = 1.0 / sqrt(norm);
        for (int i = 0; i < n_basis; ++i) {
            orbitals[index * n_basis + i] *= norm;
        }
    } else {
        orbitals[index * n_basis + 0] = 1.0;
        for (int i = 1; i < n_basis; ++i) {
            orbitals[index * n_basis + i] = 0.0;
        }
    }
}
