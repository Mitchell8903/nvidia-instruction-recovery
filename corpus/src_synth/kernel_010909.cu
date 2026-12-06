// task: Simulate credit ratings migration (int, Markov chain, N-period)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ratings: input ratings [N]
// bounds: ratings is non-empty
// launch: 1 block with N threads
extern "C" __global__ void kernel_entry(int* ratings, const int* transition_matrix, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    int current_rating = ratings[idx];
    int new_rating = 0;
    
    for (int i = 0; i < 10; ++i) { // Assuming 10 possible credit ratings
        new_rating += transition_matrix[current_rating * 10 + i] * ratings[i];
    }
    
    ratings[idx] = new_rating;
}
