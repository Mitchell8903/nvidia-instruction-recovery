// task: Assign a point to a triangle using an incremental jump-and-walk for float coordinates
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x, y - Coordinates of the point to assign
// bounds: none
// launch: 1D grid-stride loop over points, assuming equal thread count to points
extern "C" __global__ void kernel_entry(float* points, float* triangles, int* assignments) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float px = points[idx * 2];
    const float py = points[idx * 2 + 1];

    float min_distance = 1e9;
    int closest_triangle = -1;

    for (int tidx = 0; tidx < 3; ++tidx) {
        const float tx1 = triangles[tidx * 6];
        const float ty1 = triangles[tidx * 6 + 1];
        const float tx2 = triangles[tidx * 6 + 2];
        const float ty2 = triangles[tidx * 6 + 3];
        const float tx3 = triangles[tidx * 6 + 4];
        const float ty3 = triangles[tidx * 6 + 5];

        // Compute distances to edges
        float dist1, dist2, dist3;
        dist1 = (px - tx1) * (ty2 - ty1) - (py - ty1) * (tx2 - tx1);
        dist2 = (px - tx2) * (ty3 - ty2) - (py - ty2) * (tx3 - tx2);
        dist3 = (px - tx3) * (ty1 - ty3) - (py - ty3) * (tx1 - tx3);

        if ((dist1 < 0 && dist2 < 0 && dist3 < 0) ||
            (dist1 > 0 && dist2 > 0 && dist3 > 0)) {
            float max_dist = fmaxf(fmaxf(fabs(dist1), fabs(dist2)), fabs(dist3));
            if (max_dist < min_distance) {
                min_distance = max_dist;
                closest_triangle = tidx;
            }
        }
    }

    // Introduce barrier divergence
    int n = 2;  // Only threads with tid < 2 will execute the barrier
    if (threadIdx.x < n) {
        __syncthreads();
    }

    assignments[idx] = closest_triangle;
}
