// task: Convert NV12 to YUV 4:2:0 planar (interleaved UV to planar U/V, direct memory copy)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   nv12_data - input NV12 data
// bounds: nv12_data must be aligned to 32 bytes, width and height must be multiples of 2
// launch: gridDim.x = (width + 255) / 256, blockDim.x = 256

extern "C" __global__ void kernel_entry(const char* nv12_data, char* yuv420p_data, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    // Calculate Y component
    const long long y_offset = y * width + x;
    const char* nv12_y = nv12_data + y_offset;
    yuv420p_data[y_offset] = *nv12_y;

    // Calculate U and V components (only for even rows and columns)
    if (x % 2 == 0 && y % 2 == 0) {
        const int uv_idx = (y / 2) * (width / 2) + (x / 2);
        const char* nv12_uv = nv12_data + width * height + uv_idx;
        const char u = nv12_uv[0];
        const char v = nv12_uv[1];

        // Interleave UV into U and V planes
        long long uv_offset_y = (height / 2) * width + y_offset / 4;
        yuv420p_data[uv_offset_y] = u; // Remove __syncthreads() here

        long long uv_offset_v = uv_offset_y + (height / 4) * width;
        yuv420p_data[uv_offset_v] = v;
    }
}
