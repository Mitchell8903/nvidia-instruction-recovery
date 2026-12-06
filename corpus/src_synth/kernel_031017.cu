// task: Adjoint source injection for FWI, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data (input) - Adjoint source data
// bounds: src_data is a 3D array of dimensions [nz][nx][ny] with float elements
// launch: grid size must match the dimensions of src_data

extern "C" __global__ void kernel_entry(float* src_data, int nz, int nx, int ny) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idz < nz && idy < nx && idx < ny) {
        // Perform adjoint source injection
        float old_value = src_data[idz * nx * ny + idy * ny + idx];
        __syncthreads(); // Missing synchronization barrier
        src_data[idz * nx * ny + idy * ny + idx] += 1.0f; // Write phase after read phase
    }
}
