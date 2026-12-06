// task: Check Delaunay property for edges in a specific quadtree leaf (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - array of 2D points [x0, y0, x1, y1, ..., xn, yn], num_points - number of points, bounds - bounding box [minX, minY, maxX, maxY]
// bounds: num_points >= 3, bounds are tight
// launch: min grid size 1, block size multiple of 4

__device__ float distance(float x0, float y0, float x1, float y1) {
    return sqrtf((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));
}

extern "C" __global__ void kernel_entry(const float* points, int num_points, const float* bounds, bool* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points - 3) return;

    float x0 = points[idx * 2];
    float y0 = points[idx * 2 + 1];
    float x1 = points[(idx + 1) * 2];
    float y1 = points[(idx + 1) * 2 + 1];
    float x2 = points[(idx + 2) * 2];
    float y2 = points[(idx + 2) * 2 + 1];

    bool is_delaunay = true;
    for (int i = idx + 3; i < num_points; ++i) {
        float xi = points[i * 2];
        float yi = points[i * 2 + 1];
        float d0 = distance(x0, y0, xi, yi);
        float d1 = distance(x1, y1, xi, yi);
        float d2 = distance(x2, y2, xi, yi);
        if (d0 > d1 && d0 > d2) {
            if (xi * (y0 - y1) + x0 * (y1 - yi) + x1 * (yi - y0) < 0) {
                is_delaunay = false;
                break;
            }
        } else if (d1 > d0 && d1 > d2) {
            if (xi * (y1 - y2) + x1 * (y2 - yi) + x2 * (yi - y1) < 0) {
                is_delaunay = false;
                break;
            }
        } else if (d2 > d0 && d2 > d1) {
            if (xi * (y2 - y0) + x2 * (y0 - yi) + x0 * (yi - y2) < 0) {
                is_delaunay = false;
                break;
            }
        }
    }

    __syncthreads(); // Move the sync before the write to introduce a RAW race

    result[idx] = is_delaunay;
}
