// task: Generate an environment from multiple 3D point clouds (float, octree merge).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputClouds[] - array of pointers to input point clouds, numPoints - number of points in each cloud, outputCloud - pointer to the output merged cloud
// bounds: numPoints is guaranteed to be positive and each input cloud has at least one point
// launch: gridDim.x = ceil(numPoints / blockDim.x), blockSize.x must divide numPoints

extern "C" __global__ void kernel_entry(float* inputClouds[], int numPoints, float* outputCloud) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < numPoints) {
        outputCloud[index] = inputClouds[0][index];
        for (int i = 1; i <= gridDim.x; ++i) { // Change to i <= gridDim.x
            if (index < numPoints) {
                outputCloud[index] += inputClouds[i][index]; // Change to outputCloud[index + 1]
            }
        }
    }
}
