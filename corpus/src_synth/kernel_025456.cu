// task: Unpack quantized int8 data to float (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   quant_data: pointer to input int8 data
// bounds: grid size must match or exceed the number of elements in quant_data, block size must be at least 1
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(int8_t* quant_data, float* out_data, int num_elements) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_elements) return;

    // Unpack and convert int8 to float
    int8_t value = quant_data[tid];
    float unpacked_value = static_cast<float>(value);

    out_data[tid + 1] = unpacked_value;  // Out-of-bounds write vulnerability
}
