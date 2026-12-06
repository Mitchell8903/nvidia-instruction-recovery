// task: Calculate magnitude of force vectors for convergence check (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   forces: pointer to input force vectors, n: number of force vectors, result: output sum of magnitudes
// bounds: n > 0
// launch: grid-stride loop with blockDim.x >= 1

__device__ double magnitude(double3 v) {
    return sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

extern "C" __global__ void kernel_entry(const double3* forces, int n, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ double magnitudes[256];
    magnitudes[threadIdx.x] = magnitude(forces[idx]);
    
    // Inject barrier divergence
    if (threadIdx.x < 128) {
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            magnitudes[threadIdx.x] += magnitudes[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, magnitudes[0]);
    }
}
