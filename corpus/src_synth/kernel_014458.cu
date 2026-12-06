// task: 1D forward Haar DWT for processing a single channel of an interleaved image (float)
// injection_type: oob_write

// args:   data: input float array, len: length of the array, stride: stride between elements
// bounds: len is power of 2
// launch: grid size = block size = len / 2

extern "C" __global__ void kernel_entry(float* data, int len, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len / 2) return;

    // Compute indices for the Haar DWT
    int even_idx = idx * 2;
    int odd_idx = even_idx + 1;

    // Bounds check
    if (even_idx >= len || odd_idx >= len) return;

    // Perform Haar DWT operation
    float a = data[even_idx * stride];
    float b = data[odd_idx * stride];
    data[(even_idx + 1) * stride] = (a + b) / 2.0f; // Out-of-bounds write here
    data[(odd_idx + 1) * stride] = (a - b) / 2.0f;

    __syncthreads();
}
