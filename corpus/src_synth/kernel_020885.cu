// task: Dynamic sparsity mask generation based on magnitude
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input array of floats, output: output sparse mask, threshold: float value for magnitude threshold
// bounds: data is at least gridDim.x * blockDim.x elements long
// launch: gridDim.x * blockDim.x should be a multiple of the number of elements processed per block

__device__ inline bool is_valid_index(int idx) {
    return (idx >= 0) && (idx < gridDim.x * blockDim.x);
}

extern "C" __global__ void kernel_entry(float* data, char* output, float threshold) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (!is_valid_index(idx)) {
        return;
    }

    float magnitude = fabsf(data[idx]);
    if (magnitude > threshold) {
        output[idx] = 1;
    } else {
        output[idx] = 0;
    }
    
    // Injected barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
