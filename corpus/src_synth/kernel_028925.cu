// task: Generalize polygons (float, remove small features based on area)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   polygon: float* - input polygon vertices in x0,y0,x1,y1,... format
//         numVertices: int - number of vertices in the polygon
//         areaThreshold: float - minimum area to keep a feature
// bounds: numVertices > 2, areaThreshold >= 0.0
// launch: at least one thread per vertex

extern "C" __global__ void kernel_entry(float* polygon, int numVertices, float areaThreshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numVertices) {
        // Calculate the area of the triangle formed by the current vertex and its two neighbors
        float x0 = polygon[idx * 2];
        float y0 = polygon[idx * 2 + 1];
        float x1 = polygon[(idx + 1) % numVertices * 2];
        float y1 = polygon[(idx + 1) % numVertices * 2 + 1];
        float x2 = polygon[(idx + 2) % numVertices * 2];
        float y2 = polygon[(idx + 2) % numVertices * 2 + 1];

        float area = abs(x0*(y1 - y2) + x1*(y2 - y0) + x2*(y0 - y1)) / 2.0;

        // If the area is less than the threshold, discard this vertex
        if (area < areaThreshold) {
            // Mark this vertex for removal by setting its coordinates to NaN
            polygon[idx * 2] = __int_as_float(0x7FC00000); // NaN for x-coordinate
            polygon[idx * 2 + 1] = __int_as_float(0x7FC00000); // NaN for y-coordinate
        }

        if (threadIdx.x % 2 == 0) { // Divergent barrier
            __syncthreads();
        }
    }
}
