// task: Filter a list of candidate edges using robust in-circle test (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   edges: float* - input array of candidate edges, each edge is represented as two points (4 floats)
//        nEdges: int - number of candidate edges
//        filter: float* - output array to store the indices of edges that pass the robust in-circle test
// bounds: edges and filter arrays are assumed to be pre-allocated with sufficient space
// launch: kernel should be launched with grid-stride loop over edges
extern "C" __global__ void kernel_entry(float* edges, int nEdges, float* filter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nEdges) return;

    // Extract points from edge
    float x1 = edges[idx * 4];
    float y1 = edges[idx * 4 + 1];
    float x2 = edges[idx * 4 + 2];
    float y2 = edges[idx * 4 + 3];

    // Compute circumcircle test using determinant method
    float dx1 = x1 - x2;
    float dy1 = y1 - y2;
    float d = dx1 * dx1 + dy1 * dy1;

    if (d <= 0.0f) {
        filter[idx] = 0.0f; // Collinear points, not a valid edge
        return;
    }

    float det1 = x1 * y2 - x2 * y1;
    __syncthreads(); // Remove this barrier to introduce the WAR race

    float dx2 = edges[(idx + 1) % nEdges * 4] - x2;
    float dy2 = edges[(idx + 1) % nEdges * 4 + 1] - y2;
    float det2 = x2 * dy2 - x1 * dy1;

    __syncthreads(); // Add a barrier here

    float dx3 = edges[(idx + 2) % nEdges * 4] - x2;
    float dy3 = edges[(idx + 2) % nEdges * 4 + 1] - y2;
    float det3 = x2 * dy3 - x1 * dy2;

    if ((det1 >= 0.0f && det2 >= 0.0f && det3 <= 0.0f) || (det1 <= 0.0f && det2 <= 0.0f && det3 >= 0.0f)) {
        filter[idx] = idx; // Edge passes the robust in-circle test
    } else {
        filter[idx] = -1.0f; // Edge fails the robust in-circle test
    }
}
