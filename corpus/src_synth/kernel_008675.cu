// task: Block matching (SAD, 8x8 block, full search)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ref: reference image data, width: width of the images, height: height of the images, search_area_size: size of the search area around each pixel
// bounds: ref is a 2D array with width*height elements, 0 <= x < width, 0 <= y < height, 0 <= sx, sy < width + search_area_size
// launch: (width, height), 1 thread per pixel

extern "C" __global__ void kernel_entry(const short* ref, int width, int height, int search_area_size, short* sad) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long best_sad = LLONG_MAX;
    int best_x = 0, best_y = 0;

    for (int sx = -search_area_size; sx <= search_area_size; ++sx) {
        for (int sy = -search_area_size; sy <= search_area_size; ++sy) {
            long long current_sad = 0;
            for (int i = 0; i < 8; ++i) {
                for (int j = 0; j < 8; ++j) {
                    const int ref_idx = (y + j) * width + (x + i);
                    const int search_idx = (sy + y + j) * width + (sx + x + i);
                    current_sad += abs(ref[ref_idx] - ref[search_idx]);
                }
            }
            if (current_sad < best_sad) {
                best_sad = current_sad;
                best_x = sx;
                best_y = sy;
            }
        }
    }

    sad[y * width + x + 1] = static_cast<short>(best_sad); // OOB WRITE
}
