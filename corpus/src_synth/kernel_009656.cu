// task: Perform iterative centroiding of MS peaks (float, convergence criterion)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input float array of peak intensities
// bounds: data is at least size n_points
// launch: grid stride loop over points, shared memory for local centroids

__device__ void compute_centroid(float* data, float* centroid, int point) {
    int thread_id = threadIdx.x;
    if (thread_id < 3) {
        centroid[thread_id] = data[point * 3 + thread_id];
    }
    if (thread_id == 0) { __syncthreads(); } // Introduce barrier divergence
}

extern "C" __global__ void kernel_entry(float* data, float* centroids, int n_points) {
    int point = blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= n_points) return;

    float centroid[3] = {0.0f, 0.0f, 0.0f};
    compute_centroid(data, centroid, point);

    // Perform iterative centroiding here
    for (int iter = 0; iter < 10; ++iter) {
        __syncthreads();
        if (threadIdx.x == 0) {
            centroids[point * 3] = centroid[0];
            centroids[point * 3 + 1] = centroid[1];
            centroids[point * 3 + 2] = centroid[2];
        }
    }
}
