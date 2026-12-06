// task: Compute the average distance of each Voronoi cell to its site (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* points - input array of point coordinates (x, y)
// bounds: points is a 2D array with dimensions width x height
// launch: gridDim.x = width / blockDim.x, gridDim.y = height / blockDim.y

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float* points, float* distances, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float siteX = points[idx];
        float siteY = points[idy + width];

        float sumDist = 0.0f;
        int count = 0;

        for (int i = 0; i < width; ++i) {
            for (int j = 0; j < height; ++j) {
                if (i != idx || j != idy + width) {
                    float px = points[i];
                    float py = points[j + width];
                    float dist = distance(siteX, siteY, px, py);
                    sumDist += dist;
                    count++;
                }
            }
        }

        distances[idy * width + idx] = (count > 0) ? sumDist / count : 0.0f;
    }
}
