// task: Float 1D Viterbi algorithm for decoding (trellis path computation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - float array of observation probabilities; size N
// bounds: input_data must be at least N elements long
// launch: 1 block, N threads
extern "C" __global__ void kernel_entry(float* input_data, int* output_path, int N) {
    extern __shared__ float shared_mem[];

    int tid = threadIdx.x;
    if (tid >= N) return;

    shared_mem[tid] = input_data[tid];
    // Removed __syncthreads();

    for (int step = 1; step < N; ++step) {
        float max_prob = -1.0f;
        int max_idx = -1;
        for (int state = 0; state < step + 1; ++state) {
            if (shared_mem[state] > max_prob) {
                max_prob = shared_mem[state];
                max_idx = state;
            }
        }

        if (tid >= N - step) return;

        float current_prob = input_data[tid + step] * max_prob;
        if (current_prob > shared_mem[tid]) {
            shared_mem[tid] = current_prob;
            output_path[tid] = max_idx;
        }
    }

    // __syncthreads();  // Uncommented to avoid the data race
    if (tid == 0) {
        for (int i = 1; i < N; ++i) {
            if (shared_mem[i] > shared_mem[output_path[i]]) {
                output_path[0] = i;
            }
        }
    }
}
