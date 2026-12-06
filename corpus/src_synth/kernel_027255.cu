// task: Perform 8x8 Inverse Integer DCT with descaling after dequantization and bias removal (int)
// injection_type: waw_data_race

// args:   input: Pointer to the input block of 64 integers, dequantized and bias removed. output: Pointer to the output block of 64 integers.
// bounds: input/output are pointers to arrays of size at least 64 integers.
// launch: gridDim.x * blockDim.x = 1, blockDim.x >= 8

extern "C" __global__ void kernel_entry(int* input, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 64) {
        int row[8];
        for (int j = 0; j < 8; ++j) {
            row[j] = input[idx * 8 + j];
        }
        
        int dct_row[8];
        dct_row[0] = row[0]; // DC component
        
        for (int k = 1; k <= 7; ++k) {
            dct_row[k] = 0;
            for (int n = 0; n < 8; ++n) {
                dct_row[k] += row[n] * cos((2 * n + 1) * k * M_PI / 16);
            }
        }
        
        // Injected WAW race by removing the conditional check
        output[idx * 8 + idx % 8] = dct_row[idx % 8]; // Unconditionally write to the same address
    }
}
