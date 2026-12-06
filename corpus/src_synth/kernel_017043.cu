// task: Propagate 2D BML Traffic Model next state, modeling merging traffic with probabilistic outcomes.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *traffic_in, float *traffic_out, int width, int height, float merge_prob
// bounds: 0 <= x < width, 0 <= y < height
// launch: One block per row with blockDim.x = width and gridDim.x = height

extern "C" __global__ void kernel_entry(float *traffic_in, float *traffic_out, int width, int height, float merge_prob) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= width || y >= height) return;

    float current_traffic = traffic_in[y * width + x];
    float next_traffic = 0.0f;

    // Propagate traffic in four directions
    if (x > 0) next_traffic += traffic_in[y * width + (x - 1)];
    if (x < width - 1) next_traffic += traffic_in[y * width + (x + 1)];
    if (y > 0) next_traffic += traffic_in[(y - 1) * width + x];
    if (y < height - 1) next_traffic += traffic_in[(y + 1) * width + x];

    // Apply merge probability
    next_traffic = fminf(next_traffic, current_traffic + merge_prob);

    // Write the result back to output array
    traffic_out[y * width + x] = next_traffic; // WAW race vulnerability
}
