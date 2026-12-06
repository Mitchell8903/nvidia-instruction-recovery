// task: Batched Matrix Transpose for 3D tensors (batch of matrices)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input 3D tensor data (float), out_data - output 3D tensor data (float)
// bounds: in_data and out_data are properly allocated and aligned for the given dimensions
// launch: gridDim.x * blockDim.x >= out_data_depth, gridDim.y * blockDim.y >= in_data_width, gridDim.z * blockDim.z == batch_size
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int in_data_depth, int in_data_width, int batch_size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size * in_data_width * in_data_depth) return;

    int batch_idx = tid / (in_data_width * in_data_depth);
    long long in_linear_index = batch_idx * in_data_width * in_data_depth + tid % (in_data_width * in_data_depth);
    int in_col = in_linear_index / in_data_depth;
    int in_row = in_linear_index % in_data_depth;

    out_data[tid] = in_data[in_row * in_data_width * in_data_depth + in_col * in_data_depth + batch_idx]; // OOB write
}
