// task: Optical flow prediction using recurrent network cell (e.g., GRU, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_prev: Pointer to previous frame data [input_width * input_height * channels]
//         input_curr: Pointer to current frame data [input_width * input_height * channels]
//         output_flow: Pointer to store the predicted optical flow [output_width * output_height * 2]
// bounds: input_prev and input_curr must be contiguous in memory.
// launch: Grid size should match the number of spatial locations (output_width * output_height).
//         Block size is up to developer preference, but typically smaller for fine-grained operations like this.

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(const float* input_prev, const float* input_curr, float* output_flow,
                                        int input_width, int input_height, int channels, int output_width, int output_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= output_width || y >= output_height) return;

    long long idx_prev = ((long long)y * input_width + x) * channels;
    long long idx_curr = idx_prev + input_prev[channels * input_width * input_height];

    float sum = 0.0f;
    for (int c = 0; c < channels; ++c) {
        sum += input_prev[idx_prev + c] * input_curr[idx_curr + c];
    }

    // Removed __syncthreads()
    float flow_x = sigmoid(sum);
    float flow_y = -sigmoid(-sum);

    output_flow[(y * output_width + x) * 2] = flow_x;
    output_flow[(y * output_width + x) * 2 + 1] = flow_y;
}
