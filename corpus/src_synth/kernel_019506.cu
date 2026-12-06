// task: Perform non-maximal suppression on FAST scores (3x3 window, int).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   scores: input FAST scores, shape (H, W), int
// bounds: H >= 3, W >= 3
// launch: grid stride loop

extern "C" __global__ void kernel_entry(int* scores, int H, int W) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < H * W) {
        int h = idx / W;
        int w = idx % W;

        if (h > 0 && h < H - 1 && w > 0 && w < W - 1) {
            int center = scores[idx];
            bool is_maximal = true;

            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    if (i != 0 || j != 0) {
                        int neighbor_idx = (h + i) * W + (w + j);
                        if (scores[neighbor_idx] >= center) {
                            is_maximal = false;
                            break;
                        }
                    }
                }
                if (!is_maximal) break;
            }

            if (!is_maximal) scores[idx] = 0;
        } else {
            scores[idx] = 0; // Boundary pixels are not considered
        }

        __syncthreads(); // Introduce barrier divergence
    }
}
