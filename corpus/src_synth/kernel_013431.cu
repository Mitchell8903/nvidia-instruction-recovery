// task: Compute 3D slice from 4D data volume (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data - pointer to input 4D data volume (float*), dimensions - array of 4 dimensions (int[4]), out_slice - pointer to output slice (float*), slice_idx - index of the slice along the fourth dimension (int)
// bounds: dimensions[0] > 0, dimensions[1] > 0, dimensions[2] > 0, dimensions[3] > 0, slice_idx < dimensions[3]
// launch: gridDim.x * blockDim.x >= dimensions[0], gridDim.y * blockDim.y * blockDim.z >= dimensions[1] * dimensions[2]

__device__ float get4DValue(float* src_data, int* dimensions, int x, int y, int z, int w) {
    return src_data[w * dimensions[3] + z * dimensions[2] + y * dimensions[1] + x];
}

extern "C" __global__ void kernel_entry(float* src_data, int* dimensions, float* out_slice, int slice_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dimensions[0]) return;

    for (int y = 0; y < dimensions[1]; ++y) {
        for (int z = 0; z < dimensions[2]; ++z) {
            out_slice[idx * dimensions[1] * dimensions[2] + y * dimensions[2] + z] = get4DValue(src_data, dimensions, idx, y, z, slice_idx);
        }
    }
}
