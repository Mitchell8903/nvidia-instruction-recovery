// task: Compute pressure tensor components from atomic virial and kinetic terms (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pressure_tensor: double* - output array of pressure tensor, size = 3*N
//        atom_virial: double* - input array of atomic virials, size = 3*N^2
//        atom_kinetic: double* - input array of atomic kinetic energies, size = N
// bounds: N > 0
// launch: grid stride loop, N divisible by blockDim.x

__device__ void calculate_pressure_tensor(double *pressure_tensor, const double *atom_virial, const double *atom_kinetic, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double virial_sum[3] = {0.0};
    for (int i = 0; i < N; ++i) {
        virial_sum[0] += atom_virial[idx*9 + i*6];
        virial_sum[1] += atom_virial[idx*9 + i*6 + 3];
        virial_sum[2] += atom_virial[idx*9 + i*6 + 5];
    }

    pressure_tensor[idx*3 + 0] = virial_sum[0] / (3.0 * N);
    pressure_tensor[idx*3 + 1] = virial_sum[1] / (3.0 * N); // Removed __syncthreads()
    pressure_tensor[idx*3 + 2] = virial_sum[2] / (3.0 * N);
}

extern "C" __global__ void kernel_entry(double *pressure_tensor, const double *atom_virial, const double *atom_kinetic, int N) {
    calculate_pressure_tensor(pressure_tensor, atom_virial, atom_kinetic, N);
}
