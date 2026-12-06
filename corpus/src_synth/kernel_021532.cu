// task: Identify global best food source (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *food_sources - array of food sources, each is a distance metric
// bounds: gridDim.x * blockDim.x <= number_of_food_sources
// launch: gridDim.x * blockDim.x must be less than or equal to the number of food sources

extern "C" __global__ void kernel_entry(float *food_sources) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float best_source = food_sources[0];
    for (long long i = 1; i < gridDim.x * blockDim.x; ++i) {
        if (food_sources[i] < best_source) {
            best_source = food_sources[i];
        }
    }

    __shared__ float shared_best[256];
    shared_best[threadIdx.x] = best_source;
    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (shared_best[threadIdx.x] > shared_best[threadIdx.x + s]) {
                shared_best[threadIdx.x] = shared_best[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        food_sources[idx] = shared_best[0];
    }
}
