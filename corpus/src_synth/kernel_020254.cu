// task: Compute atomic charges from electrostatic potential fitting (double, iterative fit)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p: double* - pointer to electrostatic potential grid
//        q: double* - pointer to charge distribution grid
//        n: int     - number of grid points (linear dimension)
// bounds: 0 <= i, j, k < n
// launch: grid-stride loop over (i, j, k)

__device__ double calculate_charge(double p_i, double q_j) {
    return p_i * q_j;
}

extern "C" __global__ void kernel_entry(double* p, double* q, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j < n; ++j) {
        for (int k = 0; k < n; ++k) {
            double charge = calculate_charge(p[i], q[j]);
            // Update charge distribution with calculated charge
            q[k] += charge;
        }
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
