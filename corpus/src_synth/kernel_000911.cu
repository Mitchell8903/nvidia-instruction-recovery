// task: Layer Normalization, float32, using warp-level reduction for mean/variance.
// injection_type: raw_data_race

// args:   x: input data, y: output data, gamma: scaling factor, beta: shift factor
// bounds: None
// launch: (n/32+1)*blockDim.x threads

extern "C" __global__ void kernel_entry(float* x, float* y, const float* gamma, const float* beta, int n) {
    __shared__ float shared_data[32];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        float sum = 0.0f, sum2 = 0.0f;

        // Warp-level reduction for mean and variance
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            float val = x[i];
            sum += val;
            sum2 += val * val;
        }

        if (threadIdx.x == 0) {
            shared_data[threadIdx.x] = sum / n;
            shared_data[31] = sum2 / n;
        }
        __syncthreads();

        float mean = __shfl_xor_sync(0xFFFFFFFF, shared_data[0], 31);
        float var = __shfl_xor_sync(0xFFFFFFFF, shared_data[31], 31) - mean * mean;

        // Write to output
        y[idx] = gamma[idx % n] * (x[idx] - mean) / sqrt(var + 1e-5f) + beta[idx % n];
    }
}
