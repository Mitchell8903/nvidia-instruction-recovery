// task: Binarize 8x8 float grid based on fixed percentage of top values (e.g., top 10%) for aHash-like output
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input 8x8 float grid, output: output 8x8 char grid, threshold: percentage of top values to consider for binarization
// bounds: input and output grids are exactly 8x8 in size
// launch: at least one thread per element (16 threads)
extern "C" __global__ void kernel_entry(float* input, char* output, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    __shared__ float s_data[8];
    s_data[threadIdx.x] = input[idx];

    // Find the threshold value
    float max_val = -1.0f;
    for (int i = 0; i < 8; ++i) {
        if (s_data[i] > max_val) {
            max_val = s_data[i];
        }
    }

    // Apply thresholding
    output[idx] = (input[idx] > max_val * threshold) ? 255 : 0;

    __syncthreads();
}
