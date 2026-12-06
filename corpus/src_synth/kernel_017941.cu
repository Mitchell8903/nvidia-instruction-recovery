// task: Compute 2D visibility graph from polygons (float, intersection tests).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   polys: Array of polygon vertices as float pointers
// bounds: polys is a valid array with polys_size polygons, each with at least 3 vertices
// launch: Launch with grid size (numPolys, 1) and block size (1, 1)
extern "C" __global__ void kernel_entry(float** polys, int* polys_sizes, float* visibility, int numPolys) {
    int polyIdx = blockIdx.x;
    if (polyIdx >= numPolys) return;

    const float* polygon = polys[polyIdx];
    int polySize = polys_sizes[polyIdx];

    for (int i = 0; i < polySize - 2; ++i) {
        for (int j = i + 1; j < polySize - 1; ++j) {
            bool isVisible = true;
            for (int k = 0; k < polySize - 2; ++k) {
                if (i != k && j != k) {
                    float x1 = polygon[i * 2];
                    float y1 = polygon[i * 2 + 1];
                    float x2 = polygon[j * 2];
                    float y2 = polygon[j * 2 + 1];
                    float x3 = polygon[k * 2];
                    float y3 = polygon[k * 2 + 1];

                    float dx1 = x2 - x1;
                    float dy1 = y2 - y1;
                    float dx2 = x3 - x1;
                    float dy2 = y3 - y1;

                    if (dx1 * dy2 == dy1 * dx2) continue; // Parallel lines

                    float det = dx1 * dy2 - dy1 * dx2;
                    float t1 = (x1 * dy2 - y1 * dx2) / det;
                    float t2 = (x3 * dy1 - y3 * dx1) / det;

                    if ((t1 >= 0 && t1 <= 1) && (t2 >= 0 && t2 <= 1)) {
                        isVisible = false;
                        break;
                    }
                }
            }

            int idx = polyIdx * (polySize - 2) * (polySize - 3) / 2 + i * (polySize - 3) / 2 + j - i - 1;
            visibility[idx] = isVisible ? 1.0f : 0.0f; // Removed __syncthreads() here
        }
    }
}
