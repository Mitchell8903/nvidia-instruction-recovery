// task: Evaluate basis function values phi(r) at a grid point for contracted Gaussians, shared memory precomputation.
// injection_type: safe

// args:   r - global pointer to input coordinates (float*), n - number of points (int)
// bounds: r must be accessible in global memory with bounds [0..n-1]
// launch: grid-stride loop, block size > 1 required

#include <cuda_runtime.h>

__device__ float gaussian(float r, float a, float b) {
    return a * exp(-b * r * r);
}

extern "C" __global__ void kernel_entry(float* phi, const float* r, int n, float* params) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    // Precompute shared memory
    extern __shared__ float shared[];
    int s_idx = threadIdx.x;
    shared[s_idx] = 0.0f;
    __syncthreads();

    // Shared parameters
    const float a1 = params[0];
    const float b1 = params[1];
    const float a2 = params[2];
    const float b2 = params[3];

    for (int i = 0; i < blockDim.x; ++i) {
        int j = idx + i;
        if (j >= n) break;

        // Evaluate basis function values
        shared[s_idx] += gaussian(r[j], a1, b1);
        shared[s_idx] += gaussian(r[j], a2, b2);
    }
    
    __syncthreads();

    // Reduce shared memory to global memory
    int tid = threadIdx.x;
    while (tid > 0) {
        int i = tid - 1;
        shared[i] += shared[tid];
        tid >>= 1;
    }

    if (threadIdx.x == 0) {
        phi[idx] = shared[0];
    }
}
