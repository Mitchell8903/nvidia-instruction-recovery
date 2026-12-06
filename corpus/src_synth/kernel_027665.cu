// task: Motion vector clipping to frame boundaries (int16 MV)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mv: pointer to motion vectors (int16)
//         width: frame width (int)
//         height: frame height (int)
//         max_x: maximum x boundary (int)
//         max_y: maximum y boundary (int)
// bounds: width, height, max_x, max_y are positive
// launch: grid-stride loop over all motion vectors

extern "C" __global__ void kernel_entry(int16_t* mv, int width, int height, int max_x, int max_y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = mv[idx];
    int y = mv[idx + width];

    if (x < 0) x = 0;
    else if (x > max_x - 1) x = max_x - 1;

    if (y < 0) y = 0;
    else if (y > max_y - 1) y = max_y - 1;

    if (threadIdx.x % 2 == 0) __syncthreads(); // Injected barrier divergence

    mv[idx] = static_cast<int16_t>(x);
    mv[idx + width] = static_cast<int16_t>(y);
}
