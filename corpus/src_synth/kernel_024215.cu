// task: Linear 1D array interpolation (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float x0, float y0, float x1, float y1, float x) {
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int index0 = idx / 2;
    int index1 = index0 + 1;

    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input_data[index0];
    shared_input[threadIdx.x + blockDim.x / 2] = input_data[index1];

    // Removed the synchronization barrier
    if (index1 < num_elements) {
        output_data[idx] = interpolate(shared_input[threadIdx.x], shared_input[threadIdx.x], 
                                      shared_input[threadIdx.x + blockDim.x / 2], 
                                      shared_input[threadIdx.x + blockDim.x / 2], 
                                      idx);
    }
}
