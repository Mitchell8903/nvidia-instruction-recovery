// task: K-Means: Identify K-Means cluster closest to a query point (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   q - Query point coordinates
// bounds: N is number of points, K is number of clusters, D is dimensionality
// launch: 1 block per cluster, 1 thread per point
extern "C" __global__ void kernel_entry(float *q, float *points, float *centers, int *closest_clusters) {
    int cluster_id = blockIdx.x;
    const int N = gridDim.y; // Number of points
    const int D = blockDim.y; // Dimensionality

    float min_distance = 1e38f; // Initialize to a large value
    int closest_point_id = -1;

    // Grid-stride loop over all points
    for (int point_id = threadIdx.x + blockIdx.y * blockDim.x; 
         point_id < N; 
         point_id += blockDim.x * gridDim.y) {
        
        float distance = 0.0f;
        for (int d = 0; d < D; ++d) {
            distance += (q[d] - points[point_id * D + d]) * (q[d] - points[point_id * D + d]);
        }

        if (distance < min_distance) {
            min_distance = distance;
            closest_point_id = point_id;
        }
    }

    // Write the result back to global memory
    __syncthreads(); // Ensure all distances are calculated before reduction
    centers[cluster_id * N + closest_point_id] = 1.0f; // Mark the closest point for this cluster without atomicity

    __syncthreads(); // Ensure marking is complete

    // Reduction to find the global minimum distance
    float local_min_distance = min_distance;
    if (D > 1) {
        #pragma unroll
        for (int stride = D / 2; stride > 0; stride /= 2) {
            __syncthreads();
            if (threadIdx.x < stride) {
                if (local_min_distance > centers[cluster_id * N + closest_point_id - stride]) {
                    local_min_distance = centers[cluster_id * N + closest_point_id - stride];
                    closest_point_id -= stride;
                }
            }
        }
    }

    // Write the final result back to global memory
    if (threadIdx.x == 0) {
        closest_clusters[blockIdx.x] = closest_point_id;
    }
}
