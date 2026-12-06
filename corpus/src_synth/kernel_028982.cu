// task: Query 2D Quadtree for points within radius (float, batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input array of floats representing 2D coordinates [x, y]
//         bounds - input array of floats representing 2D bounding box [xmin, ymin, xmax, ymax]
//         radius - input float representing the search radius
//         result - output array of bools indicating whether each point is within the radius
// bounds: points has at least n elements, bounds has exactly 4 elements, radius > 0
// launch: grid-stride loop over points

extern "C" __global__ void kernel_entry(float* points, float* bounds, float radius, char* result) {
    const int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    const long long nPoints = *reinterpret_cast<long long*>(bounds + 4);

    if (pointIndex >= nPoints) return;

    const float x = points[2 * pointIndex];
    const float y = points[2 * pointIndex + 1];

    const float xmin = bounds[0];
    const float ymin = bounds[1];
    const float xmax = bounds[2];
    const float ymax = bounds[3];

    if (x < xmin || x > xmax || y < ymin || y > ymax) {
        result[pointIndex] = 0;
    } else {
        const float centerX = (xmin + xmax) / 2.0f;
        const float centerY = (ymin + ymax) / 2.0f;
        const float dx = x - centerX;
        const float dy = y - centerY;
        // Remove __syncthreads()
        result[pointIndex] = dx * dx + dy * dy <= radius * radius;
    }
}
