// task: Calculate an ant's partial tour cost to date (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   tour[] - array of indices representing the tour
// bounds: tour size is at least 2, tour[i] is in [0, tour_size)
// launch: grid-stride loop with 1 thread per city

extern "C" __global__ void kernel_entry(double *cost, const int *tour, const double *distances, int tour_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < tour_size - 1) {
        int from = tour[idx];
        int to = tour[idx + 1];
        __syncthreads();
        cost[0] += distances[from * tour_size + to];
    }
}
