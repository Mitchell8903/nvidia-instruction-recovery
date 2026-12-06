// task: Perform batched 512-bit modular exponentiation (varying exponents, global memory)
// injection_type: waw_data_race

// args:   d_in: input numbers, d_exp: exponents, d_out: output numbers, N: number of elements
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(char* __restrict__ d_in, char* __restrict__ d_exp, char* __restrict__ d_out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    unsigned char in_val = static_cast<unsigned char>(d_in[idx]);
    unsigned char exp_val = static_cast<unsigned char>(d_exp[idx]);

    // WAW data race vulnerability injected here
    d_out[idx] = 0;  // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS

    for (int i = 0; i < 8; ++i) {
        if ((exp_val >> i) & 1) {
            unsigned char out_val = (d_out[idx] * in_val) % 257;
            d_out[idx] = static_cast<char>(out_val);
        }
        in_val = (in_val * in_val) % 257;
    }
}
