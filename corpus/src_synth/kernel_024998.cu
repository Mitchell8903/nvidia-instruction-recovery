// task: DBSCAN: Assign noise label to points not assigned to any cluster
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input point coordinates (float), labels: output labels (int), n_points: number of points, eps: neighborhood radius, min_pts: minimum points in a cluster
// bounds: 0 <= i < n_points for all accesses to data and labels
// launch: 1 block with at least n_points threads

__device__ int assign_noise(int* labels, long long idx) {
    if (labels[idx] == -1) {
        labels[idx] = 0;
    }
    return labels[idx];
}

extern "C" __global__ void kernel_entry(float* data, int* labels, int n_points, float eps, int min_pts) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_points) {
        return;
    }

    int label = assign_noise(labels, idx + 1); // Out-of-bounds read

    __syncthreads();
}
