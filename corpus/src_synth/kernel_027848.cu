// task: Convert `float` to `int32` audio samples with scaling
// injection_type: oob_read

// args:   float* input, int32_t* output, int length
// bounds: length > 0
// launch: grid-stride loop; linear access pattern

extern "C" __global__ void kernel_entry(float* input, int32_t* output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    float sample = input[idx];  // Out-of-bounds read introduced here

    int32_t scaled_sample = static_cast<int32_t>(sample * 32767.0f);

    // Bounds check
    if (scaled_sample > 32767) scaled_sample = 32767;
    if (scaled_sample < -32768) scaled_sample = -32768;

    output[idx] = scaled_sample;
}
