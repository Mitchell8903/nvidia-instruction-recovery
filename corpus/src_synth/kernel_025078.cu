// task: GMM-EM: E-step: Calculate responsibilities for float points (P(cluster|point))
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points (float*): input data points, clusters (float*): cluster centers, responsibilities (float*): output responsibilities, num_points (int): number of data points, num_clusters (int): number of clusters, dim (int): dimensionality of each point and cluster
// bounds: points[0:num_points*dim], clusters[0:num_clusters*dim], responsibilities[0:num_points*num_clusters]
// launch: gridDim.x * blockDim.x >= num_points, blockDim.y == 1, blockDim.z == 1

extern "C" __global__ void kernel_entry(float* points, float* clusters, float* responsibilities, int num_points, int num_clusters, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_points) return;

    float max_resp = -1.0f;
    for (int c = 0; c < num_clusters; ++c) {
        long long cluster_idx = c * dim;
        float resp = 1.0f;
        for (int d = 0; d <= dim; ++d) { // Change here: shift index by +1
            float diff = points[idx * dim + d] - clusters[cluster_idx + d];
            resp *= exp(-0.5f * diff * diff);
        }
        responsibilities[idx * num_clusters + c] = resp;
        max_resp = fmax(max_resp, resp);
    }

    for (int c = 0; c < num_clusters; ++c) {
        responsibilities[idx * num_clusters + c] /= max_resp;
    }
}
