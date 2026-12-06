// task: Chroma motion estimation for 8x8 block (CbCr, SAD)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ref: Reference frame, cur: Current frame, stride: Stride of frames, sad: Output SAD
// bounds: ref and cur are 8x8 blocks, stride is at least 16 to accommodate 8x8 blocks
// launch: gridDim.x = gridDim.y = 1; blockDim.x = blockDim.y = 1

__device__ int sad8x8(const char* ref, const char* cur, int stride) {
    int sum = 0;
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 9; ++x) { // Out-of-bounds read here
            int diff = ref[y * stride + x] - cur[y * stride + x];
            sum += diff * diff;
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const char* ref, const char* cur, int stride, unsigned short* sad) {
    int idx = threadIdx.x;
    if (idx < 64) {
        sad[idx] = static_cast<unsigned short>(sad8x8(ref + (idx / 8) * stride, cur + (idx / 8) * stride, stride));
    }
}
