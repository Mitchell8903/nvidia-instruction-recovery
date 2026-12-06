// task: DBSCAN: Build a k-d tree (or similar) from scratch for float points (simplified)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input array of floats, [in], nPoints * dim
// bounds: nPoints > 0, dim > 0
// launch: grid-stride loop over each point

extern "C" __global__ void kernel_entry(const float* points, int* tree, int nPoints, int dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPoints) return;

    for (int d = 0; d < dim; ++d) {
        // Insert point into k-d tree
        int node = 0;
        while (node != -1) {
            const float key = points[idx * dim + d];
            const int child = (key > points[node * dim + d]) ? 1 : 0;

            if (tree[node * 2 + child] == -1) {
                tree[node * 2 + child] = idx; // Out-of-bounds write here
                break;
            } else {
                node = tree[node * 2 + child];
            }
        }
    }
}
