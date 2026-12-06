// task: Float 1D Thresholding (y[i]=x[i]>T ? 1 : 0)
// injection_type: oob_read

// args:   x[0:N-1]: input float array; T: threshold value; y[0:N-1]: output int array
// bounds: N > 0, T is a valid float
// launch: N threads in 1 block

extern "C" __global__ void kernel_entry(const float* x, float T, int* y, long N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds read vulnerability
        y[idx] = x[idx] > T ? 1 : 0;
    }
}
