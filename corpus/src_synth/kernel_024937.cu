// task: K-Means: Assign int8 points to nearest int8 centroid
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input int8 points array
// bounds: points size is a multiple of blockDim.x * gridDim.x, centroids are valid
// launch: (points_size + blockDim.x - 1) / blockDim.x blocks per grid

extern "C" __global__ void kernel_entry(int8_t* points, const int8_t* centroids, float* distances, int point_count, int centroid_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= point_count) return;

    int8_t* point = points + tid;
    float min_distance = __FLT_MAX__;
    int nearest_centroid = -1;

    for (int i = 0; i < centroid_count; ++i) {
        const int8_t* centroid = centroids + i * centroid_count;
        float distance = 0.0f;
        for (int j = 0; j < centroid_count; ++j) {
            int8_t diff = point[j] - centroid[j];
            distance += static_cast<float>(diff) * diff;
        }
        if (distance < min_distance) {
            min_distance = distance;
            nearest_centroid = i;
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent thread barrier

    distances[tid] = min_distance;
}
