// task: Extract 4x4 LL subband from Daubechies D4 wavelet coefficients (2 levels deep) for wHash
// injection_type: raw_data_race

// args:   input: Daubechies D4 wavelet coefficients, output: extracted LL subband
// bounds: input is 64x64, output is 16x16
// launch: gridDim.x * blockDim.x == 256, gridDim.y * blockDim.y == 1

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;

    const int x = idx % 16;
    const int y = idx / 16;

    // Extract LL subband
    const int input_idx = 4 * (y * 8 + x);
    output[y * 16 + x] = input[input_idx]; // Missing __syncthreads() or replaced with __threadfence()
}
