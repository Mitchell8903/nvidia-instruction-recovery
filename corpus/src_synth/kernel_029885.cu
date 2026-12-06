// task: Update site positions for CVD iteration based on normalized centroids (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sites: pointer to the array of site positions (float)
//         centroids: pointer to the array of centroid positions (float)
//         counts: pointer to the array of centroid counts (int)
// bounds: sites and centroids have the same size, counts has length equal to the number of centroids
// launch: sites and centroids should be allocated on device with sufficient space for all threads

__device__ void update_site(float* site, float* centroid, int count) {
    if (count == 0) return;
    
    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;
    __syncthreads();
    
    for (int i = 0; i < count; ++i) {
        sum_x += centroid[i * 3];
        sum_y += centroid[i * 3 + 1];
        sum_z += centroid[i * 3 + 2];
    }
    if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence
    
    float avg_x = sum_x / count;
    float avg_y = sum_y / count;
    float avg_z = sum_z / count;
    __syncthreads();
    
    site[0] = avg_x;
    site[1] = avg_y;
    site[2] = avg_z;
}

extern "C" __global__ void kernel_entry(float* sites, float* centroids, int* counts) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < counts[0]) { // Assuming the number of centroids is always at least 1
        update_site(sites + idx * 3, centroids, counts[idx]);
    }
}
