// task: Intra prediction mode decision for 32x32 block (multiple modes, SAD cost)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sad(const char* input, long long row_bytes, int x, int y) {
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            sum += abs(input[(y + i) * row_bytes + x + j]);
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const char* input, long long row_bytes, const char* modes, float* costs) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    for (int block_y = blockIdx.y * blockDim.y; block_y < 32; block_y += blockDim.y) {
        for (int block_x = blockIdx.x * blockDim.x; block_x < 32; block_x += blockDim.x) {
            char ref_value = input[block_y * row_bytes + block_x];
            float best_cost = SCHAR_MAX;
            int best_mode = -1;

            for (int mode_idx = 0; mode_idx < 9; ++mode_idx) {
                char mode = modes[mode_idx];
                float cost = sad(input, row_bytes, block_x + tx, block_y + ty);
                if (cost < best_cost) {
                    best_cost = cost;
                    best_mode = mode_idx;
                }
            }

            costs[(block_y / blockDim.y * gridDim.x + block_x / blockDim.x) * 9 + best_mode + 1] = best_cost; // oob write
        }
    }
}
