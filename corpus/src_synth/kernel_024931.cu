// task: K-Means: Update double centroids by normalizing sums with counts
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input data points (double)
//        n - number of data points
//        k - number of clusters
//        counts - cluster counts (int)
//        sums - sum of data points in each cluster (double)
//        centroids - centroids to update (double)
// bounds: 0 <= i < n, 0 <= j < k
// launch: grid-stride loop over all clusters

__device__ void normalizeCentroid(double* centroid, int count) {
    if (count > 0) {
        for (int d = 0; d < 3; ++d) { // Assuming 3 dimensions for simplicity
            centroid[d] /= count;
        }
    } else {
        memset(centroid, 0, sizeof(double) * 3); // Initialize to zero if no points in cluster
    }
}

extern "C" __global__ void kernel_entry(double* x, int n, int k, int* counts, double* sums, double* centroids) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    double centroid[3] = {0.0}; // Assuming 3 dimensions for simplicity

    // Grid-stride loop over all clusters
    for (int i = bid; i < k; i += gridDim.x) {
        double sum[3] = {0.0};
        int count = counts[i];

        if (count > 0) {
            // Load data points and accumulate sums
            for (long long j = tid; j < n; j += blockDim.x * gridDim.x) {
                if (j < n && sum[0] + x[j * 3 + 0] <= sums[i * 3]) { // Bounds check and early exit
                    sum[0] += x[j * 3 + 0];
                    sum[1] += x[j * 3 + 1];
                    sum[2] += x[j * 3 + 2];
                }
            }

            __syncthreads();

            if (tid == 0) {
                for (int d = 0; d < 3; ++d) {
                    centroids[i * 3 + d] += sum[d]; // Out-of-bounds write here
                }
                counts[i] += count;
            }
        }
    }

    __syncthreads();

    // Normalize centroids after reduction
    if (tid == 0) {
        for (int i = bid; i < k; i += gridDim.x) {
            normalizeCentroid(&centroids[i * 3], counts[i]);
        }
    }
}
