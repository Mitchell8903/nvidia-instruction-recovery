// task: Bin numerical features into int8 categories for tree traversal (float to int8)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - pointer to input float data
//         output_data - pointer to output int8 data
//         bin_edges - pointer to bin edges, sorted in ascending order
//         num_bins - number of bins (number of bin edges + 1)
// bounds: num_bins > 0, input_data and output_data are at least length N
// launch: grid-stride loop over input_data, block size must be >= num_bins
extern "C" __global__ void kernel_entry(float* input_data, int8_t* output_data, float* bin_edges, int num_bins) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bins - 1) return; // Ensure we do not access past the last edge

    const float value = input_data[idx];
    for (int b = 0; b <= num_bins; ++b) { // Out-of-bounds read here
        if (value <= bin_edges[b]) {
            output_data[idx] = static_cast<int8_t>(b);
            break;
        }
    }
}
