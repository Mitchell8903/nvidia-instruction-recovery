// task: Update a heatmap of road segment usage (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   heatmap: pointer to the heatmap array of floats, size: number of elements in the heatmap
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* heatmap, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        // Example operation: increment each element by 1.0
        heatmap[idx] += 1.0f;
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
