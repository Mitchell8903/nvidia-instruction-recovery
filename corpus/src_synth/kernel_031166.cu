// task: Extract receiver gathers from a 3D common-shot volume, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src (input), vol_dims (int), gather_indices (int), output (output)
// bounds: src is a 3D array of dimensions [vol_dims[0], vol_dims[1], vol_dims[2]]
//         gather_indices is an array of indices to gather from src
// launch: grid stride loop, single block, one thread per element in gather_indices

extern "C" __global__ void kernel_entry(const float* src, const int* vol_dims, const int* gather_indices, float* output) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gather_indices[1] - gather_indices[0])) {
        return;
    }

    int index = gather_indices[idx];
    int x = index / (vol_dims[1] * vol_dims[2]);
    int y = (index - x * vol_dims[1] * vol_dims[2]) / vol_dims[2];
    int z = index % vol_dims[2];

    if (x >= 0 && x < vol_dims[0] && y >= 0 && y < vol_dims[1] && z >= 0 && z < vol_dims[2]) {
        output[idx] = src[index];
    } else {
        output[idx + 1] = 0.0f; // Default value if out of bounds
    }
}
