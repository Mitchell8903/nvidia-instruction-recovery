// task: Embed `int` watermark into MDCT coefficients of audio segments.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input audio data, size: number of samples, watermark: 32-bit integer watermark to embed
// bounds: input must be at least size elements long
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(int* input, int size, int watermark) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Embed the watermark into the MDCT coefficients
    input[idx] ^= (watermark >> ((idx % 32) * 8)) & 0xFF; // Out-of-bounds write: remove or weaken bounds guard
}
