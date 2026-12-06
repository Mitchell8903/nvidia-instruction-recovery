// task: Disparity map edge preservation using a median filter variant (int16)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input disparity map, dst: output disparity map, width: image width in pixels, height: image height in pixels
// bounds: src and dst are at least (width+2)x(height+2) to account for the neighborhood expansion
// launch: 1D block of size 32 with grid stride loop

__device__ int16_t median(int16_t a, int16_t b, int16_t c, int16_t d, int16_t e, int16_t f, int16_t g, int16_t h, int16_t i) {
    int16_t arr[9] = {a, b, c, d, e, f, g, h, i};
    for (int j = 0; j < 8; ++j) {
        for (int k = j + 1; k < 9; ++k) {
            if (arr[j] > arr[k]) {
                int16_t temp = arr[j];
                arr[j] = arr[k];
                arr[k] = temp;
            }
        }
    }
    return arr[4];
}

extern "C" __global__ void kernel_entry(const short* src, short* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int16_t* src_ptr = &src[(y + 1) * (width + 2) + x + 1];
    int16_t& dst_val = dst[y * width + x];

    int16_t a = src_ptr[-width - 2];
    int16_t b = src_ptr[-width - 1];
    int16_t c = src_ptr[-width];
    int16_t d = src_ptr[-1];
    int16_t e = src_ptr[0];
    int16_t f = src_ptr[1];
    int16_t g = src_ptr[width];  // Corrected
    int16_t h = src_ptr[width + 1];
    int16_t i = src_ptr[width + 2];

    dst_val = median(a, b, c, d, e, f, g, h, i);
}
