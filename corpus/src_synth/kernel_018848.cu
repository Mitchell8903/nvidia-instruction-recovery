// task: Downsample a `float` probability map using average pooling (e.g., 2x2 window)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_map : float* - Input probability map
//         output_map : float* - Output downsampled probability map
//         width_in : int - Width of the input map
//         height_in : int - Height of the input map
//         width_out : int - Width of the output map (must be width_in / 2)
//         height_out : int - Height of the output map (must be height_in / 2)
// bounds: width_in and height_in must be even numbers
// launch: gridDim.x = width_out, blockDim.x = 16
//        gridDim.y = height_out, blockDim.y = 16

extern "C" __global__ void kernel_entry(float* input_map, float* output_map, int width_in, int height_in, int width_out, int height_out) {
    __shared__ float shared[17][17];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width_out || y >= height_out) return;

    for (int j = 0; j < 2; ++j) {
        int in_y = y * 2 + j;
        for (int i = 0; i < 2; ++i) {
            int in_x = x * 2 + i;
            if (in_x < width_in && in_y < height_in) {
                shared[j][i] = input_map[in_y * width_in + in_x];
            } else {
                shared[j][i] = 0.0f;
            }
        }
    }

    // Remove the __syncthreads() to introduce a WAR race
    // __syncthreads();

    float sum = 0.0f;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            sum += shared[j][i];
        }
    }

    output_map[y * width_out + x] = sum / 4.0f;
}
