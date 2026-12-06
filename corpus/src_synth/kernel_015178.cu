// task: Calculate `float` gravitational potential for a star using radial integration.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   r: radius grid (input), rho: density grid (input), M: total mass (output)
// bounds: r is increasing, rho is non-negative
// launch: grid-stride loop over all threads

__device__ float integrate(float *r, float *rho, int N) {
    float integral = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        if (i > 0) {
            float dr = r[i] - r[i-1];
            integral += rho[i] * (4.0f / 3.0f) * M_PI * pow(r[i], 3.0f) - integral;
        }
    }
    return integral;
}

extern "C" __global__ void kernel_entry(float *r, float *rho, float *M, int N) {
    __shared__ float shared_rho[256];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx < N) {
        shared_rho[threadIdx.x] = rho[idx];
    } else {
        shared_rho[threadIdx.x] = 0.0f;
    }

    // Remove the synchronization barrier
    // __syncthreads();

    float partial_potential = integrate(r, shared_rho, N);
    atomicAdd(M, partial_potential);

    __syncthreads();
}
