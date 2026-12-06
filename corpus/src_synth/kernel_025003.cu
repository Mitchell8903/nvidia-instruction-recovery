// task: DBSCAN: Calculate squared Euclidean distance for `epsilon`-neighborhood queries
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to input data points (float), nPoints - number of points (int), dim - dimensionality (int), epsilonSquared - squared epsilon threshold (float)
// bounds: 0 <= i < nPoints, 0 <= j < nPoints, 0 <= k < dim
// launch: 1 block per point, each thread computes distance for one pair

extern "C" __global__ void kernel_entry(float* data, int nPoints, int dim, float epsilonSquared) {
    int i = blockIdx.x; // Point index
    if (i >= nPoints) return;

    // Shared memory for point coordinates
    __shared__ float sharedPoint[256];
    int tid = threadIdx.x;
    sharedPoint[tid] = data[i * dim + tid];
    __syncthreads();

    // Compute distances to other points
    for (int j = 0; j < nPoints; ++j) {
        if (i == j) continue;

        float distSquared = 0.0f;
        for (int k = 0; k < dim && tid < dim; ++k) {
            float diff = sharedPoint[tid] - data[j * dim + k];
            distSquared += diff * diff;
        }
        __syncthreads();

        if (distSquared <= epsilonSquared) {
            // Neighborhood condition met
            // No action needed here, but could mark as neighbor
        }
    }

    // Out-of-bounds write vulnerability
    data[nPoints * dim] = 0.0f; // Write to one past the allocated range
}
