// task: Quantized Sigmoid activation (int8 input, int8 output lookup table).
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(const int8_t* xq, const int8_t* lut, int8_t* outq) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeof(xq)) {
        int8_t value = xq[idx];
        // Ensure bounds for lut access
        if (value >= 0 && value < 256) {
            outq[idx] = lut[value]; // Removed atomicAdd, removed if condition
        } else {
            // Handle out-of-bounds case, e.g., clamp to valid range
            outq[idx] = lut[0]; // Assuming lut[0] is a default value for invalid inputs
        }
    }
}
