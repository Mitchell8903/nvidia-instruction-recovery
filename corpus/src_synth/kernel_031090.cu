// task: 2D gather from seismic volume (e.g., common midpoint CMP), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input 2D seismic volume, float* of size [nz][nx]
//         out  - output 1D gather, float* of size [ngather]
//         idxs - indices for gathering, int* of size [ngather * 2], where idxs[i*2] is the z index and idxs[i*2+1] is the x index
// bounds: data is assumed to be aligned with [nz][nx]
// launch: gridDim.x = (nz + blockDim.x - 1) / blockDim.x, blockDim.x = any power of 2 <= 512
// launch: gridDim.y = (ngather + blockDim.y - 1) / blockDim.y, blockDim.y = any power of 2 <= 128
extern "C" __global__ void kernel_entry(float* data, float* out, int* idxs, int nz, int nx, int ngather) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= ngather) return;

    const int gather_idx = global_id;
    const int z_index = idxs[gather_idx * 2];
    const int x_index = idxs[gather_idx * 2 + 1];

    __syncthreads(); // Missing barrier here

    if (z_index < 0 || z_index >= nz || x_index < 0 || x_index >= nx) {
        out[gather_idx] = 0.0f; // Bounds check and initialization
    } else {
        const long long linear_index = static_cast<long long>(z_index) * nx + x_index;
        out[gather_idx] = data[linear_index];
    }
}
