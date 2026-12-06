// task: Dequantize 8x8 block with adaptive quantization step size based on local activity (float)
// injection_type: oob_read

// args:   input[8][8]: input data to dequantize; qstep[8][8]: quantization step sizes
// bounds: input and qstep are 8x8 arrays
// launch: gridDim.x * blockDim.x = gridDim.y * blockDim.y must be at least 8

extern "C" __global__ void kernel_entry(float* input, float* output, const float* qstep) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Ensure bounds
    if (x >= 8 || y >= 8) return;

    // Load data with out-of-bounds read
    float in_val = input[y * 8 + x + 1];  // Shift index by +1 to introduce OOB read
    float qstep_val = qstep[y * 8 + x];

    // Dequantize
    output[y * 8 + x] = in_val * qstep_val;
}
