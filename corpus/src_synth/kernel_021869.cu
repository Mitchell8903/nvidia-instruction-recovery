// task: Perform a segment-wise copy of a double population to shared memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_data: input data array, dst_data: output data array, num_elements: number of elements to copy per thread block, segments_per_block: number of segments in a thread block
// bounds: num_elements is positive and even; segments_per_block is positive
// launch: gridDim.x * blockDim.x must be at least ceil(num_elements / 2.0)

extern "C" __global__ void kernel_entry(double* src_data, double* dst_data, int num_elements, int segments_per_block) {
    const long long thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const long long segment_id = thread_id / (num_elements / 2);
    const long long element_id = thread_id % (num_elements / 2);

    if (segment_id >= segments_per_block || element_id >= num_elements / 2) {
        return;
    }

    __shared__ double shared_data[2];

    // Load data into shared memory
    int src_idx = segment_id * num_elements + element_id * 2;
    shared_data[0] = src_data[src_idx];
    shared_data[1] = src_data[src_idx + 1];
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Copy data from shared memory to destination
    int dst_idx = segment_id * num_elements / 2 + element_id * 2;
    dst_data[dst_idx] = shared_data[0];
    dst_data[dst_idx + 1] = shared_data[1];
}
