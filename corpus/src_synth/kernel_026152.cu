// task: Propose new parameters for a slice sampler using a log-concave envelope (float)
// injection_type: safe

// args:   float *x - input array, float *y - output array, int n - size of the arrays
// bounds: n > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float *x, float *y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = x[idx];
    }
}
