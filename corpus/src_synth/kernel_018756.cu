// task: Compute local entropy in `int` image using `shared` histogram and `log2f`
// injection_type: safe

// args:   src: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid-stride loop with dimensions (height, 1)

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* src, int* dst, int width, int height) {
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= height) return;

    extern __shared__ int sh_hist[];

    const int img_idx = idx * width;
    for (int i = 0; i < width; ++i) {
        atomicAdd(&sh_hist[src[img_idx + i]], 1);
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float entropy = 0.0f;
        for (int i = 0; i < 256; ++i) {
            int count = sh_hist[i];
            if (count > 0) {
                entropy -= count * log2f(count);
            }
        }

        atomicAdd(&dst[idx], entropy);
    }
}
