// task: Compute nearest site and contribution to site centroid (float, block-local accumulation, then atomic).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* centroids, char* labels, short* counts, int n_points, int n_sites) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_points) return;

    float point[3] = {data[idx * 3], data[idx * 3 + 1], data[idx * 3 + 2]};
    float min_distance = __FLT_MAX__;
    int nearest_site = -1;

    for (int i = 0; i < n_sites; ++i) {
        float site[3] = {centroids[i * 3], centroids[i * 3 + 1], centroids[i * 3 + 2]};
        float distance = 0.0f;
        
        for (int d = 0; d < 3; ++d) {
            distance += (point[d] - site[d]) * (point[d] - site[d]);
        }
        
        if (distance < min_distance) {
            min_distance = distance;
            nearest_site = i;
        }
    }

    __shared__ float centroid[3];
    __shared__ int count;

    if (threadIdx.x == 0) {
        centroid[0] = 0.0f;
        centroid[1] = 0.0f;
        centroid[2] = 0.0f;
        count = 0;
    }

    atomicAdd(&count, 1);
    atomicAdd(&centroid[0], point[0]);
    atomicAdd(&centroid[1], point[1]);
    atomicAdd(&centroid[2], point[2]);

    if (threadIdx.x == 0) {
        centroids[nearest_site * 3] += centroid[0]; // Removed __syncthreads()
        centroids[nearest_site * 3 + 1] += centroid[1];
        centroids[nearest_site * 3 + 2] += centroid[2];
        counts[nearest_site]++;
    }
}
