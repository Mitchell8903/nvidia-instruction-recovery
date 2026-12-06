// task: Apply a `float` vertical smoothing filter to atmospheric temperature profiles.
// injection_type: oob_write

// args:   temperatures[]: input atmospheric temperature profiles
// bounds: temperatures is a 1D array of length n with valid values for all indices
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* temperatures, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = max(0, idx - 1); i <= min(n, idx + 1); ++i) { // OOB WRITE: Changed 'n - 1' to 'n'
        sum += temperatures[i];
    }

    temperatures[idx] = sum / 3.0f;
}
