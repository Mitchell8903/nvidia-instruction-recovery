// task: Filter demand outliers (float, thresholding, stream compaction).
// injection_type: safe

#include <cuda_runtime.h>

// args:   demands: input array of demands, float* out_filtered_demands: output array for filtered demands, float threshold: threshold value to filter by, int num_demands: number of demands to process
// bounds: demands and out_filtered_demands must be valid pointers. num_demands must be non-negative.
// launch: gridDim.x * blockDim.x >= num_demands

extern "C" __global__ void kernel_entry(float* demands, float* out_filtered_demands, float threshold, int num_demands) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_demands) {
        if (demands[idx] > threshold) {
            out_filtered_demands[threadIdx.x] = demands[idx];
        } else {
            out_filtered_demands[threadIdx.x] = 0.0f; // or some sentinel value
        }
    }

    __syncthreads();

    if (idx < blockDim.x) {
        int write_idx = atomicAdd(&out_filtered_demands[num_demands], 1);
        if (write_idx < num_demands) {
            out_filtered_demands[write_idx] = out_filtered_demands[idx];
        }
    }
}
