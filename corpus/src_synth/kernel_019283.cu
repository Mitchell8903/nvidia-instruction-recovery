// task: Confidence map generation from uniqueness ratio (float)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Vulnerability: one past the end
        float uniqueness_ratio = input[idx];  // Out-of-bounds read
        // Ensure the value is within [0, 1]
        if (uniqueness_ratio < 0.0f) {
            uniqueness_ratio = 0.0f;
        } else if (uniqueness_ratio > 1.0f) {
            uniqueness_ratio = 1.0f;
        }
        output[idx] = uniqueness_ratio;
    }
}
