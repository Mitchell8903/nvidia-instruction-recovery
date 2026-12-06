// task: Extract isosurface from TSDF volume (marching cubes, float, texture memory for TSDF).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* tsdf, 
    const char* mask, 
    float isovalue, 
    unsigned int* output, 
    int width, 
    int height, 
    int depth) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    int idx = x + y * width + z * width * height;
    if (mask[idx] == 0) return;

    float tsdf_value = tsdf[idx]; // OOB read here: idx should be < width*height*depth
    if (tsdf_value < isovalue && tsdf_value > -isovalue) {
        output[idx] = 1;
    } else {
        output[idx] = 0;
    }
}
