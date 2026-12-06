// task: Evaluate 4D integral with Stratified Sampling (non-uniform strata boundaries from global memory), Threefry4x32_10 RNG, and per-stratum cooperative group float reduction, passing stratum ID to kernel.
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: pointer to 4D function values (float), n: number of points in each dimension (int), boundaries: pointer to strata boundaries (float4)
// bounds: n > 0, boundaries is a valid array of length n+1 for each dimension
// launch: grid size must match the number of strata

extern "C" __global__ void kernel_entry(float* f, int n, const float4* boundaries) {
    // Calculate global index within the function values
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    // Convert global index to 4D coordinates
    int x = ix % n;
    int y = (ix / n) % n;
    int z = (ix / (n*n)) % n;
    int w = (ix / (n*n*n));

    // Calculate stratum ID based on function value
    float fx = f[ix * n*n*n + iy * n*n + iz * n + w];
    int stratum_id = 0;

    for (int i = 1; i <= n+1; ++i) {
        if (fx < boundaries[i].x) break;
        ++stratum_id;
    }

    // Ensure bounds checking
    if (ix >= n*n*n*n || iy >= n*n*n || iz >= n*n || w >= n) return;

    // Initialize shared memory for reduction
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < blockDim.x * blockDim.y * blockDim.z) {
        sdata[tid] = fx;
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(&f[ix * n*n*n + iy * n*n + iz * n + w], sdata[0]);
    }
}
