// task: Optimize production sequence for reduced setup times (float, TSP variant, local search).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n - number of cities, x - city coordinates, tour - initial tour, best_tour - output best tour
// bounds: n > 0, x is a pointer to an array of float arrays with at least 2 elements each
// launch: grid-stride loop over tours, block size < n

__device__ float distance(float* x, int i, int j) {
    return sqrtf((x[2*i] - x[2*j]) * (x[2*i] - x[2*j]) + (x[2*i+1] - x[2*j+1]) * (x[2*i+1] - x[2*j+1]));
}

__device__ void swap(int* tour, int i, int j) {
    int temp = tour[i];
    tour[i] = tour[j];
    tour[j] = temp;
}

extern "C" __global__ void kernel_entry(int n, float* x, int* tour, int* best_tour) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n - 1) return;

    for (int i = tid; i < n - 1; ++i) {
        swap(tour, i, i + 1);
        float new_cost = 0.0f;
        for (int j = 0; j < n; ++j) {
            int next_j = (j == n - 1) ? 0 : j + 1;
            new_cost += distance(x, tour[j], tour[next_j]);
        }
        if (new_cost < distance(x, best_tour[0], best_tour[n-1])) {
            for (int k = 0; k < n; ++k) {
                atomicExch(&best_tour[k], tour[k]); // Injected non-atomic write
            }
        }
        swap(tour, i, i + 1);
    }
}
