// task: Convert dense feature vector to sparse representation (thresholding) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* in_vec - input dense feature vector
//         float threshold - value below which elements are considered zero
//         int* out_indices - output array for indices of non-zero elements
//         float* out_values - output array for values of non-zero elements
//         int* out_size   - size of the resulting sparse representation (output)
// bounds: input and output arrays are properly allocated; valid grid/block sizes
// launch: one block per row, one thread per element in the row

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* in_vec, float threshold, int* out_indices, float* out_values, int* out_size) {
    int row_idx = blockIdx.x;
    int elem_idx = threadIdx.x;

    // Calculate global index
    long long global_idx = static_cast<long long>(row_idx) * blockDim.x + elem_idx;

    if (global_idx < blockDim.x * gridDim.x) {
        float value = in_vec[elem_idx];

        // Apply sigmoid activation
        value = sigmoid(value);

        // Thresholding
        if (value > threshold) {
            (*out_size)++;
            out_indices[*out_size] = static_cast<int>(elem_idx);
            out_values[*out_size] = value;
        }
    }

    __syncthreads();
}
