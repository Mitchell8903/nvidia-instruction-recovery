// task: Monte Carlo simulation for credit rating transitions (int, N-year horizon, coherent probabilities)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ratings_data: input ratings data, transition_matrix: transition matrix, output_ratings: output ratings
// bounds: ratings_data and transition_matrix are well-formed, output_ratings is allocated to hold N years of results
// launch: N threads per block, B blocks

__device__ float safe_divide(float num, float denom) {
    return (denom == 0.0f) ? 0.0f : (num / denom);
}

extern "C" __global__ void kernel_entry(int* ratings_data, float* transition_matrix, int* output_ratings, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int current_rating = ratings_data[idx];
    float transition_prob = 0.0f;

    // Compute the next rating using the transition matrix
    for (int i = 0; i < 10; ++i) { // Assuming there are 10 possible ratings
        if (current_rating == i) {
            transition_prob = transition_matrix[i * 10 + current_rating];
            break;
        }
    }

    // Apply the transition probability to the current rating
    int next_rating = current_rating + safe_divide(transition_prob, 0.2f); // Assuming a step of 0.2 for simplicity

    // Clamp the next rating within valid bounds
    if (next_rating < 0) next_rating = 0;
    if (next_rating >= 10) next_rating = 9;

    // Write the result to output_ratings with out-of-bounds write vulnerability
    output_ratings[idx + 1] = next_rating; // Shifted write index by +1
}
