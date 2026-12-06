// task: Search a spectral library using spectral contrast angle (double, batched)
// injection_type: safe

// args:   query_spectral_contrast: double* input spectral contrast array of size [batch_size]
// bounds: batch_size > 0, block_size > 0, grid_size * block_size >= batch_size
// launch: grid_size * block_size must cover all elements in query_spectral_contrast

extern "C" __global__ void kernel_entry(double* query_spectral_contrast, double* result, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    // Example operation: calculate the absolute value
    result[idx] = fabs(query_spectral_contrast[idx]);
}
