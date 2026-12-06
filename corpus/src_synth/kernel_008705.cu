// task: Inverse quantization 8x8 block (int16_t, per-coefficient quantizer)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: [in] Pointer to the input data array of int16_t values.
//         output_data: [out] Pointer to the output data array of float values.
//         quantizers: [in] Pointer to the quantizer array of int16_t values.
//         block_size: [const] The size of the block (always 8 in this case).
// bounds: input_data, output_data, and quantizers must be valid pointers.
//         Each pointer points to a linearly accessible memory region large enough for 64 elements.
// launch: Must be launched with a grid stride loop for 8x8 blocks.

extern "C" __global__ void kernel_entry(const int16_t* input_data, float* output_data, const int16_t* quantizers, int block_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard
    // if (idx >= 64) return;

    const int16_t quantizer = quantizers[idx];
    const int16_t value = input_data[idx];

    float output_value = static_cast<float>(value);
    output_value /= static_cast<float>(quantizer);

    // Shift the write index by +1
    output_data[idx + 1] = output_value;
}
