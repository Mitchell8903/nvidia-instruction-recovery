// task: Extract 16x16 LH subband from Haar wavelet coefficients for a variant wHash (float)
// injection_type: oob_read

// args:   input_data: pointer to the input Haar wavelet coefficients
// bounds: input_data is at least (2^levels * 16 * 16) elements long, levels > 0
// launch: gridDim.x = ceil(num_rows / 16), blockDim.x = 16

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int num_rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    for (int col = 0; col < 16; ++col) {
        int index = row * 256 + col * 2 + 2; // Shift read index by +1
        output_data[row * 16 + col] = input_data[index];
    }
}
