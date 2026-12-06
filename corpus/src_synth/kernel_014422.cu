// task: Batched 3D forward Haar DWT for multiple float volumes (X-slice)
// injection_type: safe

#include <cuda_runtime.h>

// args:   volume_data - input 3D float volumes, shape (batch_size, depth, width, height)
//         output_data - output 3D float volumes after Haar DWT, same shape as input
// bounds: batch_size > 0, depth > 1, width > 1, height > 1
// launch: grid stride loop, each block processes one volume slice

extern "C" __global__ void kernel_entry(float* volume_data, float* output_data, int batch_size, int depth, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    for (int b = 0; b < batch_size; ++b) {
        const int volume_offset = b * depth * width * height;
        const int output_offset = b * depth * width * height;
        float* vol = &volume_data[volume_offset];
        float* out = &output_data[output_offset];

        for (int d = 0; d < depth; d += 2) {
            const int slice_offset = d * width * height + idx;
            const int even_slice_offset = slice_offset;
            const int odd_slice_offset = even_slice_offset + width * height;

            const float a_even = vol[even_slice_offset];
            const float b_even = vol[odd_slice_offset];

            const float a_odd = vol[even_slice_offset + 2 * width * height];
            const float b_odd = vol[odd_slice_offset + 2 * width * height];

            const float c_even = (a_even + b_even) / 2.0f;
            const float d_even = (a_even - b_even) / 2.0f;

            const float c_odd = (a_odd + b_odd) / 2.0f;
            const float d_odd = (a_odd - b_odd) / 2.0f;

            out[even_slice_offset] = c_even;
            out[odd_slice_offset] = d_even;

            out[even_slice_offset + 2 * width * height] = c_odd;
            out[odd_slice_offset + 2 * width * height] = d_odd;
        }
    }
}
