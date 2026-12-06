// task: Local alignment with multiple optimal path detection (int, limited number of paths, score threshold)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[] - input sequence 1, y[] - input sequence 2, out[] - output scores, num_paths - max number of optimal paths, score_threshold - minimum score to accept a path
// bounds: x and y are non-empty arrays with at least one element each. out is large enough to hold num_paths elements.
// launch: grid-stride loop over the pairs (i, j) where i in [0, len(x)) and j in [0, len(y))
extern "C" __global__ void kernel_entry(int* x, int* y, float* out, int num_paths, float score_threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= gridDim.x * blockDim.x || idy >= gridDim.y * blockDim.y) return;

    const int i = idx;
    const int j = idy;

    const int len_x = x[0];
    const int len_y = y[0];

    if (i < len_x && j < len_y) {
        int max_score = 0;
        for (int k = 0; k < num_paths; ++k) {
            max_score += out[k];
        }

        float current_score = 0.0f;
        // Simulate local alignment score calculation
        for (int a = i; a < len_x && current_score <= max_score + score_threshold; ++a) {
            for (int b = j; b < len_y && current_score <= max_score + score_threshold; ++b) {
                if (x[a + 1] == y[b + 1]) {
                    current_score += 1.0f;
                } else {
                    current_score -= 1.0f;
                }
            }
        }

        // Remove the __syncthreads() here to introduce a WAR race
        // __syncthreads();

        if (current_score >= score_threshold) {
            // Store the path or update the output
            int path_index = atomicAdd((int*)out, 1);
            if (path_index < num_paths) {
                out[path_index] = current_score;
            }
        }
    }
}
