// task: Simulate 2D N-state CA with a lookup table rule for int8 cells, Moore neighborhood, periodic boundaries.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int neighbor_sum(const char* input, int x, int y, int width, int height) {
    int sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = (x + j + width) % width;
            int ny = (y + i + height) % height;
            sum += input[ny * width + nx];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int states, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    char current_state = input[y * width + x];
    int neighbor_sum_val = neighbor_sum(input, x, y, width, height);

    // Lookup table simulation
    // Assuming a lookup table is available in global memory or shared memory
    // For simplicity, let's assume it's passed as an additional pointer argument
    char* rule_table;
    __shared__ char shared_rule_table[256]; // Assuming states <= 8 and using char for simplicity
    if (threadIdx.x < states * states) {
        shared_rule_table[threadIdx.x] = rule_table[threadIdx.x];
    }
    __syncthreads();

    int index = neighbor_sum_val * states + current_state;
    if (x % 2 == 0) {
        output[y * width + x] = shared_rule_table[index];
    } else {
        // Introduce barrier divergence
        __syncthreads();
    }
}
