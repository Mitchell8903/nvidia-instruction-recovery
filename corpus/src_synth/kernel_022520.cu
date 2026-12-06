// task: Compute probabilities considering a fixed number of nearest neighbors (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data_ptr: pointer to input data, type char
//         num_points: total number of points in the dataset, type int
//         num_neighbors: fixed number of nearest neighbors to consider, type int
//         output_ptr: pointer to output probabilities, type double
// bounds: num_points > 0, num_neighbors > 0
// launch: grid-stride loop over data points

__device__ double calculate_distance(char* data_ptr, int point1, int point2, int dim) {
    double distance = 0.0;
    for (int i = 0; i < dim; ++i) {
        double diff = static_cast<double>(data_ptr[point1 * dim + i] - data_ptr[point2 * dim + i]);
        distance += diff * diff;
    }
    return distance;
}

extern "C" __global__ void kernel_entry(char* data_ptr, int num_points, int num_neighbors, double* output_ptr) {
    const int point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id >= num_points) return;

    const int dim = sizeof(char) * 1; // Assuming each point is a single char for simplicity
    __shared__ double distances[256];

    distances[threadIdx.x] = calculate_distance(data_ptr, point_id, point_id, dim);
    __syncthreads();

    for (int i = 0; i < num_neighbors; ++i) {
        int neighbor_idx = threadIdx.x;
        if (neighbor_idx != i) {
            distances[neighbor_idx] = calculate_distance(data_ptr, point_id, neighbor_idx, dim);
        }
        __syncthreads();
    }

    double sum_dist = 0.0;
    for (int i = 0; i <= num_neighbors; ++i) { // Change this line
        if (distances[i] != 0.0) {
            sum_dist += distances[i];
        }
    }

    output_ptr[point_id] = sum_dist == 0.0 ? 0.0 : 1.0 / sum_dist;
}
