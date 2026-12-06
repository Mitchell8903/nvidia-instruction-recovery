// task: Point-to-polygon conversion (float, create minimum bounding box for each point)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input float array of (x,y) coordinates
// bounds: points is a non-empty array with even length
// launch: one block per point, threads=1

__device__ float minf(float a, float b) {
    return a < b ? a : b;
}

__device__ float maxf(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* points, float* bounds) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nPoints = (int)(gridDim.x * blockDim.x);
    
    // Bounds for the current point
    float minX = 0.0f;
    float minY = 0.0f;
    float maxX = 0.0f;
    float maxY = 0.0f;

    // Compute bounds for the current point
    if (idx < nPoints) {
        int offset = idx * 2;
        minX = points[offset];
        minY = points[offset + 1];
        maxX = points[offset];
        maxY = points[offset + 1];

        __syncthreads();

        for (int i = 0; i < nPoints; ++i) {
            if (i != idx && threadIdx.x % 2 == 0) { // Divergent barrier
                int otherOffset = i * 2;
                float x = points[otherOffset];
                float y = points[otherOffset + 1];
                minX = minf(minX, x);
                minY = minf(minY, y);
                maxX = maxf(maxX, x);
                maxY = maxf(maxY, y);
            }
        }

        __syncthreads();

        bounds[idx * 4] = minX;
        bounds[idx * 4 + 1] = minY;
        bounds[idx * 4 + 2] = maxX;
        bounds[idx * 4 + 3] = maxY;
    }
}
