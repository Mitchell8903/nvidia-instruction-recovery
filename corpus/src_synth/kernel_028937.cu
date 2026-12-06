// task: Transform 2D points from local to global coordinate system (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   baseX: x-coordinate of the local origin in global coordinates, float
//         baseY: y-coordinate of the local origin in global coordinates, float
//         scaleX: scaling factor for x-coordinates, float
//         scaleY: scaling factor for y-coordinates, float
//         points: array of local 2D points to transform, float[2]
// bounds: gridDim.x * blockDim.x <= number_of_points, blockIdx.y == 0, threadIdx.y == 0
// launch: (number_of_points + blockDim.x - 1) / blockDim.x, 1, 1
extern "C" __global__ void kernel_entry(float baseX, float baseY, float scaleX, float scaleY, float* points) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < blockDim.x * gridDim.x) {
        float localX = points[index * 2];
        float localY = points[index * 2 + 1];
        
        float globalX = baseX + scaleX * localX; // Read phase
        float globalY = baseY + scaleY * localY; // Read phase
        
        points[index * 2] = globalX; // Write phase
        points[index * 2 + 1] = globalY; // Write phase
    }
}
