// task: Perform perceptual dequantization for 8x8 DCT coefficients using contrast sensitivity (float)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* input) {
    int idx = threadIdx.x;
    if (idx < 64) {
        float coeff = input[idx];
        float contrast = blockIdx.x; // Assuming contrast is passed as block index for simplicity
        float dequantized_coeff = coeff * contrast;
        __syncthreads(); // Remove this to introduce race condition
        input[idx] = dequantized_coeff;
    }
}
