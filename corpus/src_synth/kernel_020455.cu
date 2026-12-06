// task: Update MP2 amplitudes (T2) iteratively using direct calculation of intermediates, double precision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_T2: output T2 amplitudes array, h_T1: input T1 amplitudes array, h_Hamiltonian: Hamiltonian matrix, n_states: number of states
// bounds: gridDim.x * blockDim.x >= n_states
// launch: 1D grid with block size that fits n_states

extern "C" __global__ void kernel_entry(double* d_T2, double* h_T1, const double* h_Hamiltonian, int n_states) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_states) return;

    double T2_i = 0.0;
    for (int j = 0; j < n_states; ++j) {
        T2_i += h_Hamiltonian[i * n_states + j] * h_T1[j];
    }
    d_T2[i] = T2_i; // Removed atomicAdd to introduce WAW race
}
