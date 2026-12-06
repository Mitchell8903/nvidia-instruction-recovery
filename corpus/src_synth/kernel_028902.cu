// task: Count points within each polygon (float, batched point-in-polygon)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: array of float coordinates [x1, y1, x2, y2, ...]
// bounds: points has at least 4 elements; polygons are non-degenerate and not crossing themselves
// launch: 1D grid with each block processing a single point

extern "C" __global__ void kernel_entry(float* points, int numPoints, float* polygonX, float* polygonY, int numPolygons, int* counts) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float x = points[idx * 2];
    float y = points[idx * 2 + 1];

    int count = 0;
    for (int i = 0; i < numPolygons; ++i) {
        bool inside = false;
        for (int j = 0, k = numPolygons - 1; j < numPolygons; k = j++) {
            float xi = polygonX[i + j];
            float yi = polygonY[i + j];
            float xk = polygonX[i + k];
            float yk = polygonY[i + k];
            if ((yi > y) != (yk > y)) {
                if (x < (xk - xi) * (y - yi) / (yk - yi) + xi) {
                    inside = !inside;
                }
            }
        }
        count += inside ? 1 : 0;

        // Remove the synchronization barrier to create a WAR race
    }

    counts[idx] = count;
}
