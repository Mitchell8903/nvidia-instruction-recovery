// task: Compute local standard deviation for each voxel in a 3D volume (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   volume: input 3D volume, mean: precomputed mean of all voxels, output: output 3D volume to store standard deviation
// bounds: volume is a 3D array with dimensions x, y, z and all elements are initialized
// launch: grid size (x,y,z) matches the volume dimensions, block size (1,1,1)
extern "C" __global__ void kernel_entry(float* volume, float mean, float* output, int x, int y, int z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                   blockIdx.y * blockDim.y * x + threadIdx.y * x +
                   blockIdx.z * blockDim.z * x * y;

    if (idx >= x * y * z) return;

    float voxel = volume[idx];
    output[idx + 1] = sqrtf(voxel * voxel - mean * mean); // OOB write
}
