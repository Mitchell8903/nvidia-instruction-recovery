// task: Sort `int` array using global memory for block-local histograms in Radix sort
// injection_type: raw_data_race

// args:   input (input array to be sorted), output (output array for sorted result), num_elements (number of elements in the array)
// bounds: num_elements > 0, input and output arrays are large enough to hold num_elements
// launch: gridDim.x * blockDim.x should be at least num_elements

extern "C" __global__ void kernel_entry(int* input, int* output, int num_elements) {
    extern __shared__ int histograms[];

    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_elements) return;

    // Initialize histograms
    for (int i = 0; i < 256; ++i) {
        histograms[threadIdx.x * 256 + i] = 0;
    }
    __syncthreads();

    // Compute histogram
    int value = input[global_id];
    atomicAdd(&histograms[(value >> (8 * threadIdx.y)) & 0xFF], 1);

    // Compute exclusive prefix sum for histograms
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            int val = histograms[threadIdx.x * 256 + (value >> (8 * threadIdx.y)) & 0xFF];
            histograms[(threadIdx.x + stride) * 256 + (value >> (8 * threadIdx.y)) & 0xFF] += val;
        }
    }

    // Compute output position
    int pos = histograms[(value >> (8 * threadIdx.y)) & 0xFF];
    if (threadIdx.x > 0) {
        histograms[(value >> (8 * threadIdx.y)) & 0xFF] -= 1;
    }

    // Write sorted value to output
    output[pos] = value;
}
