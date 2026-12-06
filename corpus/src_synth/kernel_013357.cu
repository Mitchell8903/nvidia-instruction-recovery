// task: Convert a dense 3D volume to a sparse 3D volume (COO format) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_data: float pointer to the input dense 3D volume, dims: int array of size 3 representing dimensions of the volume, dest_indices: int pointer for COO indices, dest_values: float pointer for COO values, num_nonzero: int pointer for number of non-zero elements
// bounds: dims[0] > 0, dims[1] > 0, dims[2] > 0
// launch: gridDim.x * blockDim.x >= dims[0], gridDim.y * blockDim.y >= dims[1], gridDim.z * blockDim.z >= dims[2]
extern "C" __global__ void kernel_entry(float* src_data, int* dims, int* dest_indices, float* dest_values, int* num_nonzero) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dims[0]) {
        for (long long j = blockIdx.y * blockDim.y; j < dims[1]; ++j) {
            for (long long k = blockIdx.z * blockDim.z; k < dims[2]; ++k) {
                long long linear_idx = idx + j * dims[0] + k * dims[0] * dims[1];
                if (src_data[linear_idx] != 0.0f) {
                    dest_indices[*num_nonzero * 3] = static_cast<int>(idx);
                    dest_indices[*num_nonzero * 3 + 1] = static_cast<int>(j);
                    dest_indices[*num_nonzero * 3 + 2] = static_cast<int>(k);
                    ++(*num_nonzero); // Move the synchronization barrier here
                    dest_values[*num_nonzero - 1] = src_data[linear_idx];
                }
            }
        }
    }
}
