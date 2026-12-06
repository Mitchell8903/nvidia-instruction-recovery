// task: Find trough amplitude and its index in a trace, single precision, warp-level reduction
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input float array, n - length of the array
// bounds: n > 0
// launch: (n + 255) / 256, 1

extern "C" __global__ void kernel_entry(float* data, int n, float* min_val, int* min_idx) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    __shared__ float shared_min[256];
    __shared__ int shared_idx[256];

    shared_min[tid] = data[bid * 256 + tid];
    shared_idx[tid] = bid * 256 + tid;

    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shared_min[tid + s] < shared_min[tid]) {
            shared_min[tid] = shared_min[tid + s];
            shared_idx[tid] = shared_idx[tid + s];
        }
    }

    __syncthreads(); // Moved to after the write phase

    if (tid == 0) {
        min_val[bid] = shared_min[0];
        min_idx[bid] = shared_idx[0];
    }
}
