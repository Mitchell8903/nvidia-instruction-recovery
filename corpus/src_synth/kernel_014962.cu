// task: Sum particle energies using warp-level reduction (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles - array of particle energies
// bounds: particles is a valid pointer with at least n elements
// launch: grid size should be 1, block size should be 256

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* particles, float* result, int n) {
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return; // Bounds check
    }

    __shared__ float sdata[256];
    sdata[tid] = particles[i]; // Remove the atomicCAS here
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    result[blockIdx.x] = sdata[0];
}
