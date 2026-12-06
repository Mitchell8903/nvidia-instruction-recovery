// task: Wavelet transform (Daubechies 4, 1D row-wise, float)
// injection_type: divergent_thread

// args:   in: input data array, out: output data array, N: size of the array
// bounds: N is a positive integer
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        // Daubechies 4 filter coefficients
        const float h[5] = {1.0 / 32.0, 9.0 / 32.0, 28.0 / 32.0, 9.0 / 32.0, 1.0 / 32.0};

        // Initialize output to zero
        out[idx] = 0.0f;

        // Apply Daubechies 4 filter
        for (int i = -2; i <= 2; ++i) {
            int j = idx + i;
            if (j >= 0 && j < N) {
                out[idx] += in[j] * h[i + 2];
            }
        }

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
}
