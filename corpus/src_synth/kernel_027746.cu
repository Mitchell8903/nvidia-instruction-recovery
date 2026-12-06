// task: Sample Adaptive Offset (SAO) merge mode (Y plane, uint8, cooperative groups)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   Y_plane_in: input Y plane data, Y_plane_out: output Y plane data, sao_offsets: SAO offsets, num_pixels: number of pixels in the plane
// bounds: Y_plane_in and Y_plane_out must be allocated with size >= num_pixels. sao_offsets must be allocated with size at least 4*num_pixels.
// launch: Cooperative groups required, at least one block per 16 pixels

extern "C" __global__ void kernel_entry(
    unsigned char* Y_plane_in,
    unsigned char* Y_plane_out,
    signed short* sao_offsets,
    int num_pixels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pixels) return;

    // Bounds check
    if (idx < 0 || idx >= num_pixels) return;

    // Load input data with bounds check
    unsigned char y_in = Y_plane_in[idx];
    signed short* offsets = sao_offsets + 4 * idx;

    // Apply SAO merge mode (Y plane, uint8)
    int best_offset = 0;
    int max_value = -1;

    for (int i = 0; i < 4; ++i) {
        int offset = offsets[i];
        if (offset == 0) continue; // Skip no offset

        int neighbor_idx = idx + offset;
        if (neighbor_idx < 0 || neighbor_idx >= num_pixels) continue;

        unsigned char y_neighbor = Y_plane_in[neighbor_idx];

        int value = abs(y_in - y_neighbor);
        if (value > max_value) {
            max_value = value;
            best_offset = offset;
        }
    }

    // Apply the best offset
    int final_y = y_in + best_offset; // Removed __syncthreads() here

    if (final_y < 0) final_y = 0;
    if (final_y > 255) final_y = 255;

    Y_plane_out[idx] = static_cast<unsigned char>(final_y);
}
