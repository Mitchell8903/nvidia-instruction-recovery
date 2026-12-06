// task: K-Nearest neighbor search for 2D points (double, grid-accelerated)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* points, const double* query, double* distances, int k) {
    const int point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id >= k) return;

    const int num_points = gridDim.x * blockDim.x;
    const long long num_queries = gridDim.y * blockDim.y;

    __shared__ double shared_distances[256];

    for (long long query_id = 0; query_id < num_queries; ++query_id) {
        const double* q = &query[query_id * 2];
        double dist = 0.0;
        for (int i = 0; i <= num_points; ++i) { // Out-of-bounds write here
            const double* p = &points[i * 2]; // This access is out of bounds when i == num_points
            const double dx = q[0] - p[0];
            const double dy = q[1] - p[1];
            dist += dx * dx + dy * dy;
        }
        shared_distances[threadIdx.x] = dist;
        __syncthreads();

        if (threadIdx.x < k) {
            distances[query_id * k + threadIdx.x] = shared_distances[threadIdx.x];
        }
    }
}
