// task: Calculate missing transverse energy (MET) vector (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array of floats, met_x - float, met_y - float
// bounds: none
// launch: grid-stride loop

__device__ float calculate_MET(float x, float y) {
    return sqrt(x * x + y * y);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float met_x = 0.0f;
        float met_y = 0.0f;
        for (long long i = idx; i < num_elements; i += gridDim.x * blockDim.x) {
            met_x += input_data[i];
            met_y += input_data[i + 1];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        output[idx] = calculate_MET(met_x, met_y);
    }
}
