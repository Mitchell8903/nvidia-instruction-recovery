// task: Propose new values for parameters using Hamiltonian Dynamics (double, multiple steps)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input data, n: number of elements
// bounds: x is a valid pointer to at least n doubles
// launch: grid-stride loop over n with blocks of 256 threads

extern "C" __global__ void kernel_entry(double* x, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long gid = (long long)bid * blockDim.x + tid;

    if (gid < n) {
        double v1 = x[gid];
        __syncthreads(); // Missing sync before write

        // Hamiltonian Dynamics update
        double f = -v1; // Example force function
        double p = 0.5 * v1 * v1; // Example potential energy

        for (int s = 0; s < 2; ++s) {
            v1 += 0.1 * f; // Velocity update
            x[gid] = v1 + 0.1 * p; // Position update
        }
    }
}
