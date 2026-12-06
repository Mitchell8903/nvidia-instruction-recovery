// task: Segmented min reduction of int array
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int num_segments, int segment_size) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    long long segment_start = blockIdx.x * segment_size;

    if (global_id >= segment_start && global_id < segment_start + segment_size) {
        __shared__ int shared_min[256];
        int local_min = input[global_id];

        // Load data into shared memory
        int tid = threadIdx.x;
        shared_min[tid] = local_min;
        __syncthreads();

        // Perform reduction within the block
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s && global_id + s < segment_start + segment_size) {
                shared_min[tid] = min(shared_min[tid], shared_min[tid + s]);
            }
            __syncthreads();
        }

        // Write the result to global memory
        if (tid == 0) {
            output[blockIdx.x] = shared_min[0];
        }
    }
}
