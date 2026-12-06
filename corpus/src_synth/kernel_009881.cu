// task: Apply a TopHat filter for baseline correction on 1D MS spectra using `__ldg` (float, `__ldg`)
// injection_type: safe

// args:   input_data: input MS spectrum data, output_data: output baseline-corrected spectrum
// bounds: input_data and output_data are of size at least width
// launch: grid-stride loop over the width, block_size must be 1

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    // Apply TopHat filter
    float min_val = __ldg(&input_data[idx]);
    for (int i = -2; i <= 2; ++i) {
        long long j = idx + i;
        if (j < 0 || j >= width) continue;
        min_val = fmin(min_val, __ldg(&input_data[j]));
    }
    output_data[idx] = input_data[idx] - min_val;
}
