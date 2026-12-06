// task: 1D inverse Db2 DWT on float data with explicit filter application using gather/scatter
// injection_type: safe

// args:   in_data: input 1D array of floats
// bounds: in_data is not modified; grid size is at least 1, block size is power of 2
// launch: gridDim.x * blockDim.x must be even for proper gathering/scattering

#include <cuda_runtime.h>

__device__ float db2_filter(int i) {
    if (i == -1)
        return 0.7071f;
    if (i == 0)
        return 0.7071f;
    if (i == 1)
        return -0.7071f;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    // Initialize shared memory
    __shared__ float shmem[256];
    shmem[threadIdx.x] = 0.0f;
    __syncthreads();

    // Load data into shared memory
    if (idx < blockDim.x) {
        shmem[threadIdx.x] = in_data[idx];
    }
    __syncthreads();

    // Apply inverse Db2 DWT filter
    int N = blockDim.x;
    for (int s = 1; s <= N; s *= 2) {
        if ((idx + s - 1) < N) {
            shmem[threadIdx.x] += db2_filter(s - 1) * shmem[idx + s - 1];
        }
        __syncthreads();
    }

    // Store result back to global memory
    out_data[idx] = shmem[threadIdx.x];
}
