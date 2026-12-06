// task: ReLU activation (y = max(0, x)), float32, in-place.
// injection_type: raw_data_race

// args:   input: Input array of floats, output: Output array of floats (in-place), size: Number of elements in the array.
// bounds: Assumes input and output arrays are valid pointers to at least 'size' elements each. 'size' is non-negative.
// launch: Kernel should be launched with at least one block and one thread, where block size * grid size >= 'size'.

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        __syncthreads(); // Remove this line to introduce a raw data race
        output[idx] = max(0.0f, input[idx]);
    }
}
