// task: Evaluate excited state energies using Tamm-Dancoff approximation from singles amplitudes, double.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   H    - Hamiltonian matrix (double)
//        S    - Overlap matrix (double)
//        A1   - Singles amplitude matrix (double)
//        A2   - Doubles amplitude matrix (double)
// bounds: H, S are N x N matrices
//        A1 is N x M matrix
//        A2 is N x N x M x M matrix
// launch: gridDim.x * blockDim.x >= N
//         gridDim.y * blockDim.y >= M

__device__ double compute_energy_element(double h, double s, double a1, double a2) {
    return h + 0.5 * (a1 * a1 / s + a2 * a2);
}

extern "C" __global__ void kernel_entry(const double* H, const double* S,
                                        const double* A1, const double* A2,
                                        double* E) {
    int n = gridDim.x * blockDim.x;
    int m = gridDim.y * blockDim.y;

    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= n || j >= m) return;

    double energy = 0.0;
    for (long long k = 0; k <= n; ++k) { // Out-of-bounds read here
        energy += compute_energy_element(H[i * n + k], S[k * n + i],
                                        A1[j * n + k], A2[i * n * m + j * n + k]);
    }
    E[j * n + i] = energy;
}
