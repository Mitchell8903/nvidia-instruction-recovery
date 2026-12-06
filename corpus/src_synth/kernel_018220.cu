// task: Batched image resizing (uint8, N images, fixed scale factor, bilinear)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* input,
    unsigned char* output,
    int width_in,
    int height_in,
    int channels,
    float scale_factor)
{
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (out_x >= gridDim.x * blockDim.x || out_y >= gridDim.y * blockDim.y) {
        return;
    }

    int in_x = __float2int_rn(out_x / scale_factor);
    int in_y = __float2int_rn(out_y / scale_factor);

    if (in_x < 0 || in_x >= width_in || in_y < 0 || in_y >= height_in) {
        return;
    }

    float u = out_x / scale_factor - in_x;
    float v = out_y / scale_factor - in_y;

    int in_index = (in_y * width_in + in_x) * channels;
    int out_index = (out_y * gridDim.x * blockDim.x + out_x) * channels;

    for (int c = 0; c < channels; ++c) {
        float sum = 0.0f;
        float weight_sum = 0.0f;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int neighbor_x = in_x + i;
                int neighbor_y = in_y + j;

                if (neighbor_x >= 0 && neighbor_x < width_in && neighbor_y >= 0 && neighbor_y < height_in) {
                    float weight = __powf(1.0f - sqrtf((u - i) * (u - i) + (v - j) * (v - j)), 4);
                    sum += input[in_index + c + neighbor_y * width_in * channels + neighbor_x * channels] * weight;
                    weight_sum += weight;
                }
            }
        }

        // Removed __syncthreads()
        output[out_index + c] = __float2int_rn(sum / weight_sum);
    }
}
