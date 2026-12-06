// task: Generate a 3D grid from scattered 3D points (nearest neighbor) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input array of scattered 3D points (x, y, z)
// bounds: points size is at least numPoints, dimensions are positive integers
// launch: gridDim.x * blockDim.x >= numPoints

extern "C" __global__ void kernel_entry(float* outputGrid, const float* points, int width, int height, int depth, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numPoints) {
        float x = points[idx * 3];
        float y = points[idx * 3 + 1];
        float z = points[idx * 3 + 2];

        int xIdx = int(x);
        int yIdx = int(y);
        int zIdx = int(z);

        // Bounds check
        if (xIdx >= 0 && xIdx < width && yIdx >= 0 && yIdx < height && zIdx >= 0 && zIdx < depth) {
            outputGrid[zIdx * width * height + yIdx * width + xIdx] = 1.0f;
        }
    }

    __syncthreads();
}
