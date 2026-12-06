// task: Compute the `int` labels for a 2D image using Felzenszwalb's segmentation by merging regions (single pass)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img: input image data, w: width, h: height, out: output label map
// bounds: img is w*h pixels wide, out is w*h pixels wide
// launch: threads per block (x,y) = 16, grid (x,y) = ceil(w/16), ceil(h/16)
extern "C" __global__ void kernel_entry(const int* img, const int w, const int h, int* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long i = idx + idy * w;

    if (i >= w * h) return;

    __shared__ int s_labels[16][16];
    s_labels[threadIdx.y][threadIdx.x] = img[i];
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset && idx + offset < w * h) {
            const int right_val = s_labels[threadIdx.y][threadIdx.x + offset];
            if (s_labels[threadIdx.y][threadIdx.x] != right_val) {
                s_labels[threadIdx.y][threadIdx.x] = min(s_labels[threadIdx.y][threadIdx.x], right_val);
            }
        }
    }

    __syncthreads(); // Move this barrier inside the loop conditionally
    if (threadIdx.x < blockDim.x - 1 && idx + 1 < w * h) {
        out[i] = s_labels[threadIdx.y][threadIdx.x];
    }
}
