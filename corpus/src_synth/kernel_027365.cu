// task: Find best 8x8 Intra-prediction mode by SAD using shared memory for candidate modes (int)
// injection_type: raw_data_race

// args:   pred_data: pointer to input prediction data, width: width of prediction data, sad_table: output SAD table for each mode
// bounds: width is a multiple of 8
// launch: grid=(width/8), block=8

#include <cuda_runtime.h>

__device__ int calculate_sad(const char* pred_data, const char* ref_data, int width) {
    long long sad = 0;
    for (int i = 0; i < width; ++i) {
        int diff = pred_data[i] - ref_data[i];
        sad += diff * diff;
    }
    return static_cast<int>(sad);
}

extern "C" __global__ void kernel_entry(const char* pred_data, const char* ref_data, int width, int* sad_table) {
    __shared__ char shared_pred[64];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load prediction data into shared memory
    for (int i = 0; i < 8; ++i) {
        if (tid + i * 8 < width) {
            shared_pred[tid + i * 8] = pred_data[(bid * 8 + i) * width + tid];
        }
    }

    // Calculate SAD for each candidate mode
    for (int mode = threadIdx.x; mode < 8; mode += blockDim.x) {
        int sad = calculate_sad(shared_pred, ref_data + mode * 8, width);
        __syncthreads(); // Missing sync here
        sad_table[bid * 8 + mode] = sad;
    }
}
