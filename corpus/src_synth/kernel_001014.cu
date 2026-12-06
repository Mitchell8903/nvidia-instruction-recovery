// task: Downsample 2D tensor by nearest neighbor, int8.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* __restrict__ input,
    char* __restrict__ output,
    int width_in,
    int height_in,
    int channels,
    int width_out,
    int height_out) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width_out * height_out)) return;

    const int out_x = static_cast<int>(idx % width_out);
    const int out_y = static_cast<int>(idx / width_out);

    const int in_x = out_x * (width_in / width_out);
    const int in_y = out_y * (height_in / height_out);

    for (int c = 0; c < channels; ++c) {
        output[(out_y * width_out + out_x) * channels + c] = input[(in_y * width_in + in_x) * channels + c];
    }
}
