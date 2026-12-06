// task: Batch-process multiple 2D Voronoi diagrams using stream-based allocation (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input points data; numPoints - number of points per diagram; 
//         diagrams - output Voronoi diagrams; gridWidth - width of each diagram;
// bounds: numPoints is positive and evenly divisible by blockDim.x * blockDim.y
// launch: One block processes one point, multiple blocks process multiple points concurrently.
extern "C" __global__ void kernel_entry(float* points, int numPoints, float* diagrams, int gridWidth) {
    long long pointIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIdx < numPoints) {
        float x = points[pointIdx * 2];
        float y = points[pointIdx * 2 + 1];

        for (int i = 0; i < gridWidth; ++i) {
            for (int j = 0; j < gridWidth; ++j) {
                int diagramIdx = pointIdx * gridWidth * gridWidth + i * gridWidth + j;
                float dx = x - i;
                float dy = y - j;
                if (threadIdx.x % 2 == 0) { __syncthreads(); }
                diagrams[diagramIdx] = sqrtf(dx * dx + dy * dy);
            }
        }
    }
}
