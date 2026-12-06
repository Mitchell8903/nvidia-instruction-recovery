// task: PReLU activation (y = x if x>0 else alpha*x, per-channel alpha), float32.
// injection_type: war_data_race

// args:   x[...]: input data, alpha[...]: channel-wise negative slope, y[...]: output data
// bounds: x and alpha must be of the same size; y must also be of the same size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* x, float* alpha, float* y, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Remove the synchronization barrier
        y[idx] = x[idx] > 0 ? x[idx] : alpha[idx / (blockDim.x * gridDim.x)] * x[idx];
        __syncthreads(); // Add back the synchronization barrier here
    }
}
