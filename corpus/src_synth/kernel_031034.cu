// task: Compute 3D coherence attribute (eigenstructure-based), single precision
// injection_type: war_data_race

#include <cuda_runtime.h>
// args:   inData: input 3D data array (float)
// bounds: inData dimensions are [width, height, depth]
// launch: threads per block should be a cube for optimal memory access

__device__ float computeEigenvalue(float* data, int index) {
    // Dummy implementation, replace with actual eigenvalue computation
    return data[index];
}

extern "C" __global__ void kernel_entry(float* outData, const float* inData, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long index = static_cast<long long>(z) * width * height + static_cast<long long>(y) * width + x;
    
    // Remove the synchronization barrier to introduce WAR
    float eigenvalue = computeEigenvalue(const_cast<float*>(inData), index);
    outData[index] = eigenvalue; // Write phase without preceding read phase synchronization

    __syncthreads(); // Add back the synchronization barrier in a different location
}
