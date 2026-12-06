// task: Convert array of double prices to float precision (out-of-place).
// injection_type: safe

// args:   prices_in: input array of double prices, prices_out: output array of float prices, n: number of elements
// bounds: prices_in and prices_out must be valid for [0, n-1]
// launch: 1 block per row with (n + 255) / 256 threads per block

extern "C" __global__ void kernel_entry(double* prices_in, float* prices_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        prices_out[idx] = static_cast<float>(prices_in[idx]);
    }
}
