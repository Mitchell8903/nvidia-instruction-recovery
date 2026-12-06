// task: 1D inverse Bior2.2 DWT on float data (out-of-place)
// injection_type: waw_data_race

// args:   input_data[0:N]: Input float array; output_data[0:N]: Output float array; N: Number of elements in the input array.
// bounds: N must be a power of 2, grid and block sizes are determined externally.
// launch: Grid size: (N/16)/block_size, Block size: 16

extern "C" __global__ void kernel_entry(float *input_data, float *output_data, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Forward DWT using Bior2.2 wavelet coefficients
    float a0 = input_data[idx];
    float a1 = input_data[N / 4 + idx];

    output_data[idx] = 0.7071 * (a0 + a1);
    output_data[idx] = -0.7071 * (a0 - a1); // Injected WAW race
}
