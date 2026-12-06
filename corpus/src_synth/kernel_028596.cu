// task: Segmented embedding lookup for float, where each segment sums unique IDs
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   base_ids: float* - input array of base IDs
// bounds: base_ids is at least as long as num_elements * segment_length
// launch: gridDim.x * blockDim.x >= num_elements, blockDim.x <= 256

__device__ float sum_segment(float* ids, int start_index, int end_index) {
    float sum = 0.0f;
    for (int i = start_index; i < end_index; ++i) {
        sum += ids[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* base_ids, float* output, int num_elements, int segment_length) {
    const int tid = threadIdx.x;
    const int index = blockIdx.x * blockDim.x + tid;

    if (index < num_elements) {
        float segment_sum = sum_segment(base_ids, index * segment_length, (index + 1) * segment_length);
        output[index] = segment_sum;
    }
}
