// task: Segmented sum reduction for variable-length segments, float32.
// injection_type: oob_read

// args:   input - pointer to input data, output - pointer to output data, segment_lengths - pointer to segment lengths, num_segments - number of segments
// bounds: input must be at least the sum of all segment lengths, output and segment_lengths must have space for at least num_segments elements
// launch: one block per segment, each thread in a block reduces its segment

extern "C" __global__ void kernel_entry(float* input, float* output, int* segment_lengths, int num_segments) {
    extern __shared__ float shared_data[];

    int seg_idx = blockIdx.x;
    int seg_len = segment_lengths[seg_idx];
    int thread_id = threadIdx.x;

    if (thread_id >= seg_len) return;

    // Load data into shared memory
    shared_data[thread_id] = input[seg_idx * seg_len + thread_id];  // OOB READ: change to input[seg_idx * seg_len + thread_id + 1]

    __syncthreads();

    // Segment reduction within shared memory
    for (int s = seg_len / 2; s > 0; s >>= 1) {
        if (thread_id < s) {
            shared_data[thread_id] += shared_data[thread_id + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (thread_id == 0) {
        output[seg_idx] = shared_data[0];
    }
}
