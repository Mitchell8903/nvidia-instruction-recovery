// task: Execute inverse bit-reversal permutation for 1D double2 IFFT input
// injection_type: waw_data_race

// args:   input[0]: input array of complex numbers, input[1]: length of input array
// bounds: input array size must be a power of two
// launch: gridDim.x * blockDim.x must equal input[1]

__device__ double2 bitReverse(double2* input, int index) {
    int len = 1;
    for (int i = 0; i < 31; ++i) {
        if ((index & len) != 0)
            index ^= len << 1;
        else
            index ^= len;
        len <<= 2;
    }
    return input[index];
}

extern "C" __global__ void kernel_entry(double2* input, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        double2 value = bitReverse(input, idx);
        // Injected vulnerability: non-atomic write
        input[idx] = value;  // WAW race here
    }
}
