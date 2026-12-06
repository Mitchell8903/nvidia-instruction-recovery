// task: Full search motion estimation for 16x16 block (SAD criterion)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input frame data, ref: reference frame data, out: output disparity map
// bounds: src and ref are at least 17x17 pixels in size
// launch: 16x16 grid with block size 16x16

__device__ int sad(int* src, int* ref, int x, int y, int w) {
    int sum = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int diff = src[(y + i) * w + x + j] - ref[i * w + j];
            sum += diff * diff;
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int* src, int* ref, short* out, int width) {
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;

    if (bx < width - 16 && by < width - 16) {
        int min_sad = INT_MAX;
        short disparity = 0;

        for (int disp = -8; disp <= 8; ++disp) {
            int current_sad = sad(&src[by * width + bx], &ref[(by + disp) * width + bx], disp, 0, width);
            if (current_sad < min_sad) {
                min_sad = current_sad;
                disparity = static_cast<short>(disp);
            }
        }

        out[by * (width - 16) + bx] = disparity;
    }
}
