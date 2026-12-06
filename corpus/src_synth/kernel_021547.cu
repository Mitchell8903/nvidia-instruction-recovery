// task: Find float global best food source using warp-level reduction
// injection_type: safe

#include <cuda_runtime.h>

// args:   g_bestFoodSource [output]: pointer to store the best food source found by the grid
// bounds: g_foodSources      [input]: array of food sources, size is a multiple of blockDim.x
// launch: g_numSources       [input]: number of food sources

__device__ float warp_reduce(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = __hadd(val, __shfl_xor_sync(0xFFFFFFFF, val, mask));
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* g_bestFoodSource, const float* g_foodSources, int g_numSources) {
    extern __shared__ float s_data[];
    unsigned int idx = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int warpId = threadIdx.x / 32;

    if (idx < g_numSources) {
        s_data[threadIdx.x] = g_foodSources[idx];
    } else {
        s_data[threadIdx.x] = -1.0f; // Invalid value to ignore
    }

    __syncthreads();

    for (int s = blockDim.x / 32; s > 0; s >>= 1) {
        if (warpId < s) {
            s_data[warpId] = warp_reduce(s_data[2 * warpId]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        g_bestFoodSource[blockIdx.x] = s_data[0];
    }
}
