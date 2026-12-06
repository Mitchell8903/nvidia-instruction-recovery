// task: Batched float segment min reduction across multiple segments
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_input: Input array of floats
//         d_output: Output array to store segment minima
//         segment_lengths: Array of lengths for each segment
// bounds: Each segment must have at least one element
// launch: gridDim.x * blockDim.x should be >= max(segment_lengths)
extern "C" __global__ void kernel_entry(const float* d_input, float* d_output, const int* segment_lengths) {
    __shared__ float s_min[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int segment_id = idx / *segment_lengths;
    int element_offset = idx % *segment_lengths;

    float local_min = (idx < *segment_lengths) ? d_input[idx] : INFINITY;

    // Load data into shared memory
    s_min[threadIdx.x] = local_min;

    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_min[threadIdx.x] = fmin(s_min[threadIdx.x], s_min[threadIdx.x + stride]);
        }
    }

    // Swap the order of writing to shared memory and reading it
    __syncthreads();
    float final_min = s_min[0];

    // Write result to output array
    if (threadIdx.x == 0 && segment_id < gridDim.x) {
        d_output[segment_id] = final_min;
    }
}
