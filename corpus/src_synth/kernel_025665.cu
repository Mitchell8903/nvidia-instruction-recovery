// task: Warp-wise max reduction using __shfl_down_sync (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to input data, n_elements - number of elements in input data
// bounds: n_elements must be a power of 2
// launch: gridDim.x * blockDim.x must be at least n_elements

__device__ float warpReduceMax(float val) {
    for (unsigned int s = warpSize / 2; s > 0; s >>= 1) {
        val = max(val, __shfl_down_sync(0xFFFFFFFF, val, s));
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int n_elements) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) {
        return;
    }

    float my_val = input_data[idx];
    my_val = warpReduceMax(my_val);

    __syncthreads();

    // Out-of-bounds write
    output_data[blockIdx.x] = my_val; // Change this to output_data[blockIdx.x + 1]
}
