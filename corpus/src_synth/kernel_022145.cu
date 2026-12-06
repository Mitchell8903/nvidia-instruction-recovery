// task: Select parents using a "worst-fit" strategy for a minimization problem.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* dev_distances,  // distances between potential parent pairs
    short* dev_parents,   // indices of selected parents (output)
    int num_pairs         // number of distance pairs to process
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    __shared__ float min_distance;
    __shared__ short min_index;

    if (threadIdx.x == 0) {
        min_distance = __FLT_MAX__;
        min_index = -1;
    }
    __syncthreads();

    // Load distance and calculate minimum
    const float dist = dev_distances[idx * sizeof(char)] / 255.0f;  // Convert char to float
    if (dist < min_distance) {
        min_distance = dist;
        min_index = idx;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        dev_parents[0] = min_index;
    }

    if (threadIdx.x < blockDim.x - 1) {  // Introduce divergent barrier
        __syncthreads();
    }
}
