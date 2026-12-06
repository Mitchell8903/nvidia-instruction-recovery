// task: Temperature calculation from kinetic energy (double, batched)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T - output temperature array (double*), 
//        K - input kinetic energy array (double*),
//        m - mass of particles (double),
//        N - number of particles (int)
// bounds: T and K must be allocated with size at least N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(double* T, const double* K, double m, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Divergent thread condition
        __syncthreads(); // Barrier divergence
    }
    if (idx < N) {
        T[idx] = 2.0 * K[idx] / (3.0 * m);
    }
}
