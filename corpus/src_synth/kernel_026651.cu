// task: Binarize 32x32 LL subband coefficients based on mean for 1024-bit wHash
// injection_type: safe

// args:   coefficients: input 32x32 subband coefficients as float pointer, mean: input 1024-bit mean value as float, output: output 32x32 binarized coefficients as char pointer
// bounds: coefficients[32*32], mean, output[32*32]
// launch: grid stride

extern "C" __global__ void kernel_entry(float* coefficients, float mean, char* output) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 32 * 32) {
        char val = coefficients[idx] > mean ? 1 : 0;
        output[idx] = val;
    }
}
