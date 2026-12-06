// task: Sort integers from multiple streams into a single sorted output (K-way merge)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_streams: array of input stream pointers
//         num_streams: number of input streams
//         out_stream: pointer to the output stream
// bounds: num_streams > 0, all input streams have the same length, output stream is at least as long as any input stream
// launch: grid stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(int** in_streams, int num_streams, int* out_stream) {
    extern __shared__ int shared[];

    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int value = INT_MAX;

    // Load data into shared memory
    for (int s = 0; s < num_streams; ++s) {
        if (idx < gridDim.x * blockDim.x) {
            shared[tid] = in_streams[s][idx];
            // Removed __syncthreads() here to introduce WAR race
        }
        idx += blockDim.x * gridDim.x;
    }

    // Merge data from shared memory
    int sorted_value = INT_MAX;
    for (int s = 0; s < num_streams; ++s) {
        if (lane_id == 0) {
            sorted_value = shared[s];
        }
        __syncthreads();

        for (int offset = 1; offset < blockDim.x; offset *= 2) {
            int src_lane = lane_id + offset;
            if (src_lane < blockDim.x) {
                if (__shfl_up_sync(0xFFFFFFFF, sorted_value, offset) > shared[src_lane]) {
                    sorted_value = shared[src_lane];
                }
            }
        }

        __syncthreads();
        shared[s] = sorted_value;
    }

    // Write result to output stream
    out_stream[blockIdx.x * blockDim.x + threadIdx.x] = shared[0];
}
