// task: Update precision parameters in ARD via fixed-point iteration (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: float* - Input data array
//        output_data: float* - Output data array to store the updated parameters
//        num_elements: int - Number of elements in the input and output arrays
// bounds: num_elements > 0
// launch: blockDim.x * gridDim.x >= num_elements

__device__ void update_precision(float& param, float precision) {
    float new_param = param * precision;
    if (new_param != param) {
        param = new_param;
    }
}

extern "C" __global__ void kernel_entry(
    float* input_data,
    float* output_data,
    int num_elements
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_elements) {
        return;
    }

    // Initialize shared memory if needed, but not used in this simple example

    update_precision(output_data[idx], input_data[idx]);

    __syncthreads();
}
