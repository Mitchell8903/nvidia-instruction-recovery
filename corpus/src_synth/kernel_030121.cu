// task: Copy triangle data from a temporary buffer to a final buffer (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   temp_data - pointer to temporary float buffer containing triangle data
//         final_data - pointer to final float buffer where triangle data will be copied
//         num_triangles - number of triangles to copy
// bounds: temp_data and final_data must be valid pointers; num_triangles must be non-negative
// launch: gridDim.x * blockDim.x >= num_triangles

extern "C" __global__ void kernel_entry(float* temp_data, float* final_data, int num_triangles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(num_triangles)) {
        // Race condition: missing __syncthreads()
        final_data[index] = temp_data[index];
        __syncthreads();
    }
}
