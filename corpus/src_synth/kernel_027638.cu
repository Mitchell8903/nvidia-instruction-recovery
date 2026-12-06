// task: Rescale frame to half resolution (bilinear, uint8)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_frame: input image data, width_in: input image width, height_in: input image height, out_frame: output image data, width_out: output image width, height_out: output image height
// bounds: width_in and height_in must be even numbers; width_out and height_out are half of width_in and height_in respectively
// launch: 1 block per pixel in the output frame, grid stride loop

__device__ float2 calcBilinearWeights(int x, int y, int width_in) {
    float2 weights;
    weights.x = static_cast<float>(x * 2);
    weights.y = static_cast<float>(y * 2);
    return weights;
}

extern "C" __global__ void kernel_entry(const char* in_frame, unsigned short width_in, unsigned short height_in, char* out_frame, unsigned short width_out, unsigned short height_out) {
    int idx = blockIdx.x + threadIdx.x;
    if (idx >= static_cast<int>(width_out * height_out)) return;

    int x = idx % width_out;
    int y = idx / width_out;

    float2 weights = calcBilinearWeights(x, y, width_in);

    unsigned char val11 = in_frame[(y * 2) * width_in + (x * 2)];
    unsigned char val12 = in_frame[(y * 2) * width_in + (x * 2 + 1)];
    unsigned char val21 = in_frame[((y * 2) + 1) * width_in + (x * 2)];
    unsigned char val22 = in_frame[((y * 2) + 1) * width_in + (x * 2 + 1)];

    float r11 = static_cast<float>(val11);
    float r12 = static_cast<float>(val12);
    float r21 = static_cast<float>(val21);
    float r22 = static_cast<float>(val22);

    float r = (r11 * (4.0f - weights.x - weights.y) +
               r12 * weights.x *
               (4.0f - weights.y)) +
              (r21 * weights.y *
               (4.0f - weights.x) +
               r22 * weights.x * weights.y);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    out_frame[idx] = static_cast<char>(r);
}
