// task: Find the global brightest firefly using block-level reduction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   fireflies[]: float array of firefly intensities
// bounds: grid size must be greater than or equal to 1
// launch: grid.x * blockDim.x >= number of fireflies

extern "C" __global__ void kernel_entry(float* fireflies, float* brightest) {
    extern __shared__ float shared[];

    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    // Initialize shared memory
    if (threadIdx.x < blockDim.x) {
        shared[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Load firefly intensity into shared memory
    if (global_id < n) {
        shared[threadIdx.x] = fireflies[global_id];
    }

    // Block-level reduction to find the brightest firefly
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        brightest[blockIdx.x] = shared[0];
    }
}
