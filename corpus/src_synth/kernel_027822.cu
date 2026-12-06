// task: Adaptive quantization parameter adjustment based on buffer fullness (int8)
// injection_type: oob_write

// args:   input_buffer: const int8_t*, size of buffer in elements, threshold: float, output_param: float*
// bounds: input_buffer size > 0, threshold >= 0, output_param is a valid pointer
// launch: grid_size * block_size >= input_buffer size

extern "C" __global__ void kernel_entry(const int8_t* input_buffer, int buffer_size, float threshold, float* output_param) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(buffer_size)) { // Remove bounds guard
        int value = static_cast<int>(input_buffer[index]);
        if (value > static_cast<int>(threshold)) {
            atomicAdd(output_param, 1.0f);
        }
    }
}
