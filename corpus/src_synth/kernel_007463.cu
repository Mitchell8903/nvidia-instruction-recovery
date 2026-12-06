// task: Compute cell-centered temperature using a 4th order central difference (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   temperatures_in: input temperature field at grid points
// bounds: temperatures_in is a 3D array of size x_size * y_size * z_size
// launch: block size must divide grid size in all dimensions

__device__ float central_difference(float* temperatures_in, long long idx, int x_size, int y_size) {
    __shared__ float shared_data[5];
    
    shared_data[2] = temperatures_in[idx];
    if (idx > 0) shared_data[1] = temperatures_in[idx - 1];
    else shared_data[1] = shared_data[2];
    if (idx < x_size * y_size - 1) shared_data[3] = temperatures_in[idx + 1];
    else shared_data[3] = shared_data[2];
    
    // Removed __syncthreads() here
    // __syncthreads();
    
    return (-shared_data[1] + 8 * shared_data[2] - 8 * shared_data[3] + shared_data[4]) / 12.0f;
}

extern "C" __global__ void kernel_entry(float* temperatures_out, float* temperatures_in, int x_size, int y_size, int z_size) {
    long long idx = (blockIdx.z * gridDim.y + blockIdx.y) * blockDim.x + threadIdx.x;
    
    if (idx < x_size * y_size * z_size) {
        temperatures_out[idx] = central_difference(temperatures_in, idx, x_size, y_size);
    }
}
