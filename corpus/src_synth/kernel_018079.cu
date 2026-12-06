// task: Compute gradient direction (float32, global memory, from Gx, Gy)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   Gx: input global mem gradient x, Gy: input global mem gradient y
// bounds: 1D grid-stride loop over (w, h) dimensions of image data
// launch: (gridDim.x * blockDim.x, 1), (blockDim.x, 1)

extern "C" __global__ void kernel_entry(float* Gx, float* Gy, float* output, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= w && y < h) {  // Injected out-of-bounds write
        const int idx = y * w + x;
        const float gx = Gx[idx];
        const float gy = Gy[idx];

        float grad_dir = atan2f(gy, gx);
        output[idx] = grad_dir;  // Out-of-bounds write here
    }
}
