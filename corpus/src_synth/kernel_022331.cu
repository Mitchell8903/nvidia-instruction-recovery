// task: Apply global pheromone decay using a single block reduction (float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromones, float decay_rate, int size) {
    extern __shared__ float s_data[];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int i = bid * blockDim.x + tid;

    if (i < size) {
        s_data[tid] = pheromones[i];
    } else {
        s_data[tid] = 0.0f;
    }

    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            s_data[tid] *= decay_rate;
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    // Reduce last warp
    if (tid < 32) {
        for (unsigned int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                s_data[tid] += s_data[tid + s];
            }
            __syncthreads();
        }

        // Write result for this block to global memory
        if (tid == 0) {
            pheromones[bid * blockDim.x] = s_data[0];
        }
    }
}
