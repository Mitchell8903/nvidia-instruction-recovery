// task: Triangulate 2D point set (Delaunay) - edge refinement step (float2)
// injection_type: oob_write

// args:   points: input array of float2, n_points: number of points, edges: output array of int2, n_edges: pointer to number of edges
// bounds: n_points > 0, edges has enough space for at least n_points - 1 edges
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(const float2* points, int n_points, int2* edges, int* n_edges) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n_points - 1) {
        for (int i = tid + 1; i <= n_points; ++i) { // Change: Remove bounds guard
            float dx = points[i].x - points[tid].x; // Change: Shift write index by +1
            float dy = points[i].y - points[tid].y;
            float dist = sqrt(dx * dx + dy * dy);
            if (dist > 0.0f) {
                edges[atomicAdd(n_edges, 1)] = make_int2(tid, i);
            }
        }
    }
}
