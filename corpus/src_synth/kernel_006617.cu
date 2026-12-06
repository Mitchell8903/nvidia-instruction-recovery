// task: Calculate the maximum force magnitude in the system (float, reduction).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   forces: pointer to array of float forces, n_forces: number of forces
// bounds: n_forces > 0
// launch: threads per block = warp size (32), multiple blocks per grid

__device__ float maxf(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(float *forces, int n_forces, float *result) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n_forces) { // change '<' to '<='
        shared[tid] = forces[i];
    } else {
        shared[tid] = -1.0f; // sentinel value for out-of-bounds indices
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared[tid] = maxf(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                shared[tid] = maxf(shared[tid], shared[tid + s]);
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        result[blockIdx.x] = shared[0];
    }
}
