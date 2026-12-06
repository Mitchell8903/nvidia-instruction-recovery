// task: Construct k-d tree node candidates for nearest neighbor search (float, single level).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *data - input data points array [num_points * dim]
//         int   num_points - number of data points
//         int   dim - dimensionality of data points
//         int *candidates - output candidates array [num_points * k]
//         int   k - number of candidate points to generate per query point
// bounds: num_points > 0, dim > 0, k > 0
// launch: grid-stride loop over each data point

extern "C" __global__ void kernel_entry(float *data, int num_points, int dim, int *candidates, int k) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long idx = bid + tid * blockDim.x;

    if (idx >= num_points) return;

    __shared__ float shared_data[128];
    shared_data[tid] = data[idx * dim];
    __syncthreads();

    for (int i = 1; i < dim; ++i) {
        shared_data[tid] += data[(idx + i * num_points) * dim];
        __syncthreads();
    }

    candidates[idx * k] = idx;
    float min_dist = shared_data[0];

    if (tid % 2 == 0) { // Introduce divergence here
        for (int j = 1; j < num_points; ++j) {
            if (j != idx) {
                float dist = 0.0f;
                for (int i = 0; i < dim; ++i) {
                    dist += (data[j * dim + i] - shared_data[0]) * (data[j * dim + i] - shared_data[0]);
                }
                if (dist < min_dist) {
                    min_dist = dist;
                    candidates[idx * k] = j;
                }
            }
        }
    }

    __syncthreads(); // Barrier causing divergence
}
