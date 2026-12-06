// task: Diamond search motion estimation for 16x16 block (SAD, half precision, texture for ref)
// injection_type: oob_write

// args:   in_ref[width*height] - reference frame data, width and height are multiples of 16
// bounds: width and height are multiples of 16, width >= 32, height >= 32
// launch: grid is (width/16, height/16), block is (16, 16)

#include <cuda_runtime.h>

__device__ unsigned short sad(const char* ref, const char* src, int ref_w, int src_w) {
    unsigned short sum = 0;
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            unsigned short diff = abs(ref[y * ref_w + x] - src[y * src_w + x]);
            sum += diff;
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const char* in_ref, const char* in_src, unsigned short* out_sad, int width, int height) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x * 16;
    int by = blockIdx.y * 16;

    if (bx + tx >= width || by + ty >= height) return;

    __shared__ char s_ref[17][17];
    __shared__ char s_src[17][17];

    s_ref[ty+1][tx+1] = in_ref[(by + ty) * width + (bx + tx)];
    s_src[ty+1][tx+1] = in_src[(by + ty) * width + (bx + tx)];

    __syncthreads();

    unsigned short best_sad = 0xFFFF;
    int best_x = 0, best_y = 0;

    for (int y_off = -2; y_off <= 2; ++y_off) {
        for (int x_off = -2; x_off <= 2; ++x_off) {
            if (bx + tx + x_off < 0 || by + ty + y_off < 0 ||
                bx + tx + x_off >= width || by + ty + y_off >= height) continue;

            unsigned short current_sad = sad(&s_ref[ty+1][tx+1], &s_src[y_off+2][x_off+2], width, width); // OUT-OF-BOUNDS WRITE
            if (current_sad < best_sad) {
                best_sad = current_sad;
                best_x = x_off;
                best_y = y_off;
            }
        }
    }

    out_sad[(by + ty) * (width / 16) + (bx + tx)] = best_sad;
}
