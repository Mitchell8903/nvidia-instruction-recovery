// task: Segmented variance reduction of 1D float array
// injection_type: waw_data_race

// args:   input: Pointer to input data (float), count: Number of elements in input, segment_bounds: Pointer to segment bounds (int)
// bounds: input and segment_bounds are valid pointers with sufficient memory allocated.
// launch: Grid size: 1, Block size: number of segments

extern "C" __global__ void kernel_entry(float* input, int count, int* segment_bounds) {
    int seg_index = blockIdx.x;
    if (seg_index >= gridDim.x) return;

    int start = seg_index > 0 ? segment_bounds[seg_index - 1] : 0;
    int end = segment_bounds[seg_index];

    float sum = 0.0f, mean = 0.0f, variance = 0.0f;
    __shared__ float shared_sum;

    // Load data into shared memory
    int idx = threadIdx.x + start;
    if (idx < end) {
        shared_sum = input[idx];
    } else {
        shared_sum = 0.0f;
    }
    __syncthreads();

    // Reduce sum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && idx + s < end) {
            shared_sum += input[idx + s];
        }
        __syncthreads();
    }

    // Calculate mean and variance
    int segment_size = end - start;
    if (threadIdx.x == 0) {
        sum = shared_sum;
        mean = sum / segment_size;
        for (int i = start; i < end; ++i) {
            float diff = input[i] - mean;
            variance += diff * diff;
        }
    }
    __syncthreads();

    // Write results back to global memory
    if (seg_index == 0) { // Remove the guard to cause a WAW race
        segment_bounds[seg_index] = mean; // Mean is stored in segment_bounds for simplicity
    }
}
