// task: Histogram calculation for float vector into int bins
// injection_type: safe

// args:   data (input float array), bin_count (int), output_bins (output int array)
// bounds: data must be non-null, bin_count > 0, output_bins must have at least bin_count elements
// launch: grid-stride loop over data; block size determines the number of bins processed per thread

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_val, float max_val) {
    return max(min(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(const float* data, int data_count, int bin_count, int* output_bins) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= static_cast<long long>(data_count)) return;

    float value = data[global_id];
    int bin_index = __float2int_rn(clamp(value, 0.0f, 1.0f) * bin_count);
    atomicAdd(&output_bins[bin_index], 1);
}
