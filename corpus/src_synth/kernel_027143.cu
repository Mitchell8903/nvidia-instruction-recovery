// task: Extract `int8` watermark from wavelet packet transform coefficients.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data    - input wavelet packet transform coefficients (char*)
//         output_data   - output location for watermark (char*)
//         length        - number of coefficients (int)
// bounds: length > 0
// launch: grid-stride loop, block size 256

__device__ char extract_watermark_bit(char value) {
    // Assuming the least significant bit is used for watermark
    return (value & 1);
}

extern "C" __global__ void kernel_entry(const char* input_data, char* output_data, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Extract the least significant bit as watermark
    char watermark_bit = extract_watermark_bit(input_data[idx]);
    output_data[idx] = watermark_bit;  // Out-of-bounds write: change to output_data[idx + 1]
}
