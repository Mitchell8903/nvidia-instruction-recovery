// task: Fused Transform-Quantize-Deblock for 8x8 block (int16, in-place)
// injection_type: safe

// args:   input: pointer to input data (int16), output: pointer to output data (int16)
// bounds: input and output arrays are of size at least blockIdx.x * blockDim.x + blockDim.x * 8
// launch: gridDim.x * blockDim.x must be a multiple of 8

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * 8) {
        // Transform
        int32_t value = input[idx];
        value = value * 2; // Example transform

        // Quantize
        int16_t quantized = static_cast<int16_t>(value >> 4); // Example quantization

        // Deblock
        if (threadIdx.x > 0) {
            value -= output[idx - 1];
            value += output[idx - 1] * 2; // Example deblocking
        }

        output[idx] = static_cast<int16_t>(value);
    }
}
