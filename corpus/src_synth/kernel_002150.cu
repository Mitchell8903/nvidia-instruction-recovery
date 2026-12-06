// task: Perform 3D out-of-place double2 IFFT via slice-row-column decomposition
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void ifft_slice(double2* data, int size) {
    // Perform IFFT on the slice
}

__device__ void transpose(double2* data, int rows, int cols) {
    // Transpose the matrix in-place
}

extern "C" __global__ void kernel_entry(double2* data_in, double2* out_of_place, int size_x, int size_y, int size_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < size_x && idy < size_y && idz < size_z) {
        out_of_place[idx * size_y * size_z + idy * size_z + idz] = data_in[idx * size_y * size_z + idy * size_z + idz];
        
        // Perform slice-row-column decomposition
        ifft_slice(out_of_place + idx * size_y * size_z, size_y * size_z);
        transpose(out_of_place + idx * size_y * size_z, size_y, size_z);
        ifft_slice(out_of_place + idx * size_y * size_z, size_z);
        
        // Perform final transpose
        if (threadIdx.x % 2 == 0) {
            transpose(out_of_place + idx * size_y * size_z, size_y, size_z);
        }
    }
}
