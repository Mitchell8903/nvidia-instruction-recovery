// task: Apply a time-dependent perturbation to the Hamiltonian (double complex).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   h: pointer to double complex array representing the Hamiltonian, N: size of the Hamiltonian, t: time parameter (double)
// bounds: N > 0, t >= 0
// launch: gridDim.x * blockDim.x == N

__device__ void perturb(double2* h, int N, double t) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Example perturbation: add a time-dependent imaginary part to the Hamiltonian
        h[idx].x += 0.0; // Real part remains unchanged
        h[idx].y += sin(t); // Imaginary part perturbed by sine of time
    }
}

extern "C" __global__ void kernel_entry(double2* h, int N, double t) {
    perturb(h, N, t);
}
