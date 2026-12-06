// task: Evaluate flash calculation for fixed V/L ratio (double, iterative solve for component distribution)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   V: double - volume of system
//        L: double - length of system
//        N: int    - number of components
//        C: double* - output component distribution
// bounds: V > 0, L > 0, N > 0, C != nullptr
// launch: grid-stride loop, block size should be a power of 2 for efficient shared memory usage

__device__ void updateComponent(double& value, double increment) {
    atomicAdd(&value, increment);
}

extern "C" __global__ void kernel_entry(double V, double L, int N, double* C) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const double targetRatio = V / L;
    const double initialValue = 1.0 / N;

    for (int iter = 0; iter < 100; ++iter) {
        __shared__ double sharedC[256];
        int tid = threadIdx.x;
        if (tid < N) {
            sharedC[tid] = C[idx];
        }
        __syncthreads();

        double increment = 0.0;
        for (int i = 1; i < N; ++i) {
            const double diff = sharedC[(tid + i) % N] - sharedC[tid];
            if (diff > 0 && sharedC[tid] * L / V < targetRatio) {
                increment += diff;
            }
        }

        if (threadIdx.x == 0) { // Introducing barrier divergence
            __syncthreads();
        }

        updateComponent(C[idx], increment);
    }

    C[idx] = initialValue;
}
