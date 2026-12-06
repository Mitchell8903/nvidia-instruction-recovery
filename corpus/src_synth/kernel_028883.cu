// task: Check if 2D polygon is simple (no self-intersections, batched)
// injection_type: safe

#include <cuda_runtime.h>

// args:   polygons - input array of polygons with vertices [x0, y0, x1, y1, ..., xn-1, yn-1]
//         numPolys - number of polygons in the batch
//         numVerts - number of vertices per polygon (must be >= 3)
// bounds: polygons is a valid pointer to memory allocated for at least numPolys * numVerts * 2 floats
// launch: grid stride loop, each thread processes one vertex of one polygon
extern "C" __global__ void kernel_entry(float* polygons, int numPolys, int numVerts) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numPolys * numVerts) return;

    int polyIndex = i / numVerts;
    int vertIndex = i % numVerts;

    float x0 = polygons[polyIndex * 2 * numVerts + (vertIndex == 0 ? numVerts - 1 : vertIndex - 1)] * blockDim.x;
    float y0 = polygons[polyIndex * 2 * numVerts + (vertIndex == 0 ? numVerts - 1 : vertIndex - 1)] * blockDim.y;
    float x1 = polygons[polyIndex * 2 * numVerts + vertIndex] * blockDim.x;
    float y1 = polygons[polyIndex * 2 * numVerts + vertIndex] * blockDim.y;

    for (int j = 0; j < numVerts; ++j) {
        if (j == vertIndex || j == (vertIndex + 1) % numVerts) continue;

        float x2 = polygons[polyIndex * 2 * numVerts + j] * blockDim.x;
        float y2 = polygons[polyIndex * 2 * numVerts + j] * blockDim.y;
        float x3 = polygons[polyIndex * 2 * numVerts + (j + 1) % numVerts] * blockDim.x;
        float y3 = polygons[polyIndex * 2 * numVerts + (j + 1) % numVerts] * blockDim.y;

        float cross1 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        float cross2 = (x3 - x2) * (y1 - y2) - (y3 - y2) * (x1 - x2);

        if ((cross1 > 0 && cross2 < 0) || (cross1 < 0 && cross2 > 0)) {
            // Intersection found
            return;
        }
    }

    // No intersection found, polygon is simple
}
