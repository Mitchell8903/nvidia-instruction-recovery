// task: Find nearest neighbor agent using k-d tree (double, pre-built tree)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   kdtree: pointer to pre-built k-d tree, query: query point, result: output nearest neighbor index and distance
// bounds: kdtree is a valid k-d tree, query has 3 double components
// launch: gridDim.x * blockDim.x must be at least the number of leaf nodes in the k-d tree

extern "C" __global__ void kernel_entry(double* kdtree, double* query, int* result) {
    // shared memory for loading k-d tree node data
    __shared__ double s_kdtree[256];

    // global index for accessing k-d tree and query point
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 100) { // Assuming a maximum of 100 leaf nodes in the k-d tree for simplicity
        // load k-d tree node data into shared memory
        s_kdtree[threadIdx.x] = kdtree[idx];

        // compute distance to query point (simplified example)
        double distance = 0.0;
        for (int i = 0; i < 3; ++i) {
            distance += (s_kdtree[threadIdx.x * 2] - query[i]) * (s_kdtree[threadIdx.x * 2] - query[i]);
        }
        distance = sqrt(distance);

        // store result
        if (idx == 0) {
            result[0] = idx;
            result[1] = static_cast<int>(distance);
        }
    }
}
