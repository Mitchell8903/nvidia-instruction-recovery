// task: Unpack uint8 data to float with linear scaling (uint8, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: Pointer to input uint8 data, output_data: Pointer to output float data, scale_factor: Scale factor for conversion, offset: Offset for conversion
// bounds: input_data must be valid for grid_size * block_size elements, output_data must be valid for grid_size * block_size elements
// launch: Grid-stride loop; each thread processes one element

extern "C" __global__ void kernel_entry(const unsigned char* input_data, float* output_data, float scale_factor, float offset) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    if (index <= gridDim.x * blockDim.x) {
        float value = static_cast<float>(input_data[index]);
        output_data[index] = value * scale_factor + offset;
    }
}
