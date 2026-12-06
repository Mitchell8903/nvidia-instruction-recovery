// task: Construct ant path for TSP using float probabilities and int cities
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* probabilities, int* cities, float* path_probs, int* path_cities, int num_cities) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_cities) return;

    // Initialize variables
    int current_city = cities[idx];
    float max_prob = 0.0f;
    int next_city = -1;

    // Grid-stride loop to find the city with the highest probability
    for (long long i = idx; i < num_cities * num_cities; i += blockDim.x * gridDim.x) {
        int row = i / num_cities;
        int col = i % num_cities;

        if (row != current_city && col != current_city) {
            float prob = probabilities[row * num_cities + col];
            if (prob > max_prob) {
                next_city = col;  // Move the write before the read
                max_prob = prob;
            }
        }
    }

    // Store the result
    path_probs[idx] = max_prob;
    path_cities[idx] = next_city;
}
