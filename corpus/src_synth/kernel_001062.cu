// task: Tensor slicing with dynamic offsets and sizes, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input tensor data, out_data: output tensor data,
//         start_indices: pointer to starting indices for each slice,
//         strides: pointer to strides for each slice,
//         sizes: pointer to sizes of each slice,
//         num_slices: number of slices
// bounds: all pointers are valid and aligned; indices, strides, sizes within bounds
// launch: grid-stride loop; block size (x) determines the number of slices per thread

extern "C" __global__ void kernel_entry(float* in_data, float* out_data,
                                        const int* start_indices, const int* strides,
                                        const int* sizes, int num_slices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_slices) {
        for (int i = 0; i <= sizes[idx]; ++i) { // Out-of-bounds write: change '<' to '<='
            out_data[(long long)i * strides[idx] + start_indices[idx]] = in_data[i];
        }
    }
}
