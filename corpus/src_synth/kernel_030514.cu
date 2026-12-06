// task: CEM compute specific absorption rate (SAR) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - float* pointing to the input data array
// bounds: input_data is allocated and accessible for the entire grid/block size
// launch: input_data points to a 2D array with dimensions (rows, cols) and each thread processes one element

extern "C" __global__ void kernel_entry(float* input_data, float* output_sar, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        // Compute SAR for the current element
        float sar_value = input_data[idx] * 0.1f; // Example computation
        atomicAdd(output_sar, sar_value);
    }
}
