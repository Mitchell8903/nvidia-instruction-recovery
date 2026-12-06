// task: DBSCAN: Count `epsilon`-neighbors for each float point
// injection_type: safe

#include <cuda_runtime.h>

// args:   points: pointer to an array of floats, n_points: number of points, epsilon: float distance threshold
// bounds: n_points > 0, epsilon > 0
// launch: gridDim.x = (n_points + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* points, int n_points, float epsilon, int* neighbor_counts) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_points) return;

    __shared__ float shared_points[256];
    shared_points[threadIdx.x] = points[index];
    __syncthreads();

    int count = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        if (i != threadIdx.x && shared_points[i] != -1.0f) { // Placeholder value for unprocessed points
            float dist = fabs(shared_points[threadIdx.x] - shared_points[i]);
            if (dist <= epsilon) {
                count++;
            }
        }
    }

    neighbor_counts[index] = count;
}
