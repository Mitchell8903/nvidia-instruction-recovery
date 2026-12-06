// task: Interpolating pressure field values onto a finer grid (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: pointer to source pressure field data (float), 
//         dest: pointer to destination pressure field data (float),
//         src_width: width of source pressure field,
//         src_height: height of source pressure field,
//         dest_width: width of destination pressure field,
//         dest_height: height of destination pressure field
// bounds: src_width, src_height, dest_width, dest_height are positive integers
// launch: (src_width + 16 - 1) / 16 x (src_height + 16 - 1) / 16
extern "C" __global__ void kernel_entry(float* src, float* dest, int src_width, int src_height, int dest_width, int dest_height) {
    const int src_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int src_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (src_x >= src_width || src_y >= src_height) return;

    float sum = 0.0f;
    int count = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int dest_x = src_x * 2 + dx;
            int dest_y = src_y * 2 + dy;

            if (dest_x >= 0 && dest_x < dest_width && dest_y >= 0 && dest_y < dest_height) {
                sum += src[src_y * src_width + src_x];
                count++;
            }
        }
    }

    dest[(src_y * dest_width + src_x) + 1] = sum / count; // Out-of-bounds write
}
