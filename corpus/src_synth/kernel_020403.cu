// task: Compute molecular orbital (MO) transformed ERIs (pq|rs) from AO basis, double precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ao_data - pointer to AO data array [n_ao * n_ao]
// bounds: n_ao > 0
// launch: (n_ao * n_ao) / blockDim.x, (n_ao * n_ao) / blockDim.y

extern "C" __global__ void kernel_entry(const double* ao_data, double* mo_data, int n_ao) {
    const int idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_ao || idy >= n_ao) return;

    double eri = 0.0;
    for (int p = 0; p < n_ao; ++p) {
        for (int q = 0; q < n_ao; ++q) {
            for (int r = 0; r < n_ao; ++r) {
                for (int s = 0; s < n_ao; ++s) {
                    eri += ao_data[p * n_ao + q] * ao_data[r * n_ao + s];
                }
            }
        }
    }

    // Removed __syncthreads() to introduce WAR race
    mo_data[idx * n_ao + idy] = eri;
}
