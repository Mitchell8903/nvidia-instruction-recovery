// task: Calculate the effective Hamiltonian for a driven system (complex<double>, time-dependent, sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   h_out: output array to store the effective Hamiltonian
//        h_in: input array containing the time-dependent Hamiltonian components
//        V: external potential array
//        alpha: interaction coefficient
//        dt: time step
//        N: number of states
// bounds: N > 0, h_out and h_in have size at least N*N, V has size at least N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(double* h_out, const double* h_in, const double* V, double alpha, double dt, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (long long j = 0; j < N; ++j) {
        // Removed __syncthreads() here to introduce WAR data race
        h_out[idx * N + j] = h_in[idx * N + j];
        for (long long k = 0; k < N; ++k) {
            __syncthreads(); // Ensure all threads have read V[k]
            h_out[idx * N + j] += alpha * dt * V[j] * V[k] * h_in[idx * N + k];
        }
    }

    __syncthreads(); // Ensure all writes are complete
}
