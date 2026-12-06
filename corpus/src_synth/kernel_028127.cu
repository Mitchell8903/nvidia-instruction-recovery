// task: Apply pre-emphasis filter to half audio frame (y[n]=x[n]-alpha*x[n-1])
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* x, float* y, float alpha) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= blockDim.x) return;

    // Apply pre-emphasis filter
    if (n == 0) {
        y[n] = x[n];
    } else {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        y[n] = x[n] - alpha * x[n - 1];
    }
}
