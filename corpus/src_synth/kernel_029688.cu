// task: Brute-force 2D Voronoi mapping with pre-sorted sites for cache efficiency (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* sitesX - sorted x-coordinates of sites, float* sitesY - sorted y-coordinates of sites,
//         float* pointsX - x-coordinates of points to be mapped, float* pointsY - y-coordinates of points to be mapped,
//         int* result - output array for site indices
// bounds: Each pointer is non-null, sitesX and sitesY have n elements, pointsX and pointsY have m elements.
// launch: Grid size (m/1024 + 1) x 1, block size 1024 x 1

__device__ int findClosestSite(float px, float py, const float* sitesX, const float* sitesY, int n) {
    if (n == 1) return 0;
    int left = 0, right = n - 1;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (sitesX[mid] <= px) left = mid + 1;
        else right = mid;
    }
    if (px - sitesX[left - 1] < sitesX[left] - px) return left - 1;
    return left;
}

extern "C" __global__ void kernel_entry(const float* sitesX, const float* sitesY, const float* pointsX, const float* pointsY, int* result, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m) return;

    float px = pointsX[idx];
    float py = pointsY[idx];

    // Remove __syncthreads() to introduce WAR data race
    result[idx] = findClosestSite(px, py, sitesX, sitesY, n);
}
