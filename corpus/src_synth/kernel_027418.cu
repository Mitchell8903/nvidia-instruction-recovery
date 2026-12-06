// task: Fused JPEG 8x8 FDCT and Quantization (int8, fixed-point arithmetic, global memory)
// injection_type: oob_read

// args:   input: Input 8x8 block of int8_t, quantization_table: Quantization table of int16_t, output: Output 8x8 block of int16_t
// bounds: input and output blocks are 8x8, quantization_table is 8x8
// launch: gridDim.x * blockDim.x >= 1, blockDim.y = blockDim.z = 1

extern "C" __global__ void kernel_entry(int8_t* input, int16_t* quantization_table, int16_t* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= 8) return;

    // Perform FDCT on the block
    float fdct_result[8];
    for (int i = 0; i < 8; ++i) {
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            sum += input[k * 8 + x] * cos((2 * threadIdx.y + 1) * (k + 0.5) * M_PI / 16);
        }
        fdct_result[x] = sum;
    }

    // Quantize the results
    for (int i = 0; i < 8; ++i) {
        output[i * 8 + x] = static_cast<int16_t>(fdct_result[x] / quantization_table[x]); // OOB read: quantization_table[x]
    }
}
