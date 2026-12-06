// task: Compute the nearest neighbor distances for all points in a `double` precision point cloud (double3, brute force)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input double3 point cloud, n_points - number of points, dists - output distance matrix
// bounds: points array is accessible at indices [0..n_points-1], dists array is accessible at indices [0..(n_points*(n_points-1))/2]
// launch: 1 block per point, grid size equal to n_points

__device__ double3 loadPoint(const double* points, long long idx) {
    return make_double3(points[idx * 3], points[idx * 3 + 1], points[idx * 3 + 2]);
}

__device__ __forceinline__ double distanceSquared(double3 a, double3 b) {
    double dx = a.x - b.x;
    double dy = a.y - b.y;
    double dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(const double* points, long long n_points, double* dists) {
    const long long pointIdx = blockIdx.x;

    // Load the current point
    double3 currentPoint = loadPoint(points, pointIdx);

    // Initialize the minimum distance for the current point to a large value
    double minDistSquared = __builtin_inf();

    // Compute distances to all other points using grid-stride loop
    for (long long i = 0; i < n_points; ++i) {
        if (i == pointIdx) continue;
        double3 otherPoint = loadPoint(points, i);
        double distSquared = distanceSquared(currentPoint, otherPoint);
        if (distSquared < minDistSquared) {
            minDistSquared = distSquared;
        }
    }

    // Store the minimum distance squared in the output matrix
    long long rowIdx = pointIdx * n_points - ((pointIdx + 1) * pointIdx / 2);
    dists[rowIdx] = minDistSquared; // Remove __syncthreads() here to introduce WAR race
}
