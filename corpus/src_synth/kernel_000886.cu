// task: Quantized ReLU activation (int8 input, int8 output).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in (input array), out (output array), size (number of elements)
// bounds: 0 <= i < size
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(const char* in, char* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Clamp input to the range of int8_t
    char clamped_in = max(0, min(in[idx], 127));

    // Perform ReLU and clamp output to the range of int8_t
    char relu_out = clamped_in > 0 ? clamped_in : 0;
    out[idx] = relu_out;

    // Out-of-bounds read
    char oob_value = in[idx + 1]; // Shifted index by +1
}
