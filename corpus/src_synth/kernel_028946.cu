// task: Point cloud color per vertex (int8 RGB, global memory update)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points: pointer to the input point coordinates [float]
//         colors: pointer to the output color data [int8_t]
// bounds: points[0] is the number of points
// launch: (gridSize.x * blockDim.x) >= points[0]

extern "C" __global__ void kernel_entry(float* points, int8_t* colors) {
    const long long num_points = static_cast<long long>(points[0]);
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= num_points) {  // Bounds guard weakened
        // Example operation: set all points to red
        colors[idx * 3] = 255;   // R
        colors[idx * 3 + 1] = 0; // G
        colors[idx * 3 + 2] = 0; // B
    }
}
