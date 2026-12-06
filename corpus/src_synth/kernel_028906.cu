// task: Simplify polyline using Douglas-Peucker (float, recursive, parallel subproblems)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* points - input polyline points (x, y pairs)
//         int* counts - number of points in each polyline
//         float* result - output simplified polyline points
//         float epsilon - simplification threshold
// bounds: counts[i] >= 2 for all i
// launch: one block per polyline with at least counts[i]/2 threads

__device__ float distance(const float x1, const float y1, const float x2, const float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

__device__ float perpendicularDistance(const float px, const float py, const float x1, const float y1, const float x2, const float y2) {
    return fabsf((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1) / distance(x1, y1, x2, y2);
}

__device__ void simplify(int start, int end, float epsilon, const float* points, float* result, int& resultCount, int indexOffset) {
    if (end - start <= 1) {
        return;
    }

    float maxDist = 0.0f;
    int maxIndex = start;

    for (int i = start + 1; i < end; ++i) {
        float dist = perpendicularDistance(points[2 * i], points[2 * i + 1], points[2 * start], points[2 * start + 1], points[2 * end], points[2 * end + 1]);
        if (dist > maxDist) {
            maxDist = dist;
            maxIndex = i;
        }
    }

    if (maxDist > epsilon) {
        simplify(start, maxIndex + 1, epsilon, points, result, resultCount, indexOffset);
        simplify(maxIndex, end, epsilon, points, result, resultCount, indexOffset);
    } else {
        result[2 * resultCount] = points[2 * start];
        result[2 * resultCount + 1] = points[2 * start + 1];
        ++resultCount;
    }
}

extern "C" __global__ void kernel_entry(float* points, int* counts, float* result, float epsilon) {
    const int polylineIndex = blockIdx.x;
    const int pointOffset = counts[polylineIndex] / 2;

    if (threadIdx.x < pointOffset) {
        simplify(0, counts[polylineIndex], epsilon, points + 2 * polylineIndex * counts[polylineIndex], result + 2 * polylineIndex * pointOffset, counts[polylineIndex], 2 * polylineIndex * counts[polylineIndex]);
    } else {
        __syncthreads();  // Introduce barrier divergence
    }
}
