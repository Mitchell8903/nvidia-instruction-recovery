// task: Filter array based on a condition (float, stream compaction).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input array of floats, output: Output array of floats, threshold: float value to filter by, n: size of the array
// bounds: 0 <= threshold < max(float)
// launch: 1 block per row, threads per block = min(512, n), grid.x * blockDim.x must be >= n

__device__ float clamp(float val, float min_val, float max_val) {
    return fminf(fmaxf(val, min_val), max_val);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, const float threshold, int n) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= n) return;

    __shared__ bool shared_mask[512];
    shared_mask[threadIdx.x] = input[global_idx] > threshold; // OOB READ here
    __syncthreads();

    output[global_idx] = input[global_idx] * shared_mask[threadIdx.x];
    __syncthreads();
}
