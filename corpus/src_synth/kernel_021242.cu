// task: Generate random colors for environmental objects (int, curand)
// injection_type: oob_write

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   out_color: output array of colors
// bounds: gridDim.x * blockDim.x = number of elements in out_color
// launch: none

extern "C" __global__ void kernel_entry(int* out_color, curandState* state) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    curand_init(idx, 0, 0, &state[idx]);
    int r = curand(&state[idx]) % 256;
    int g = curand(&state[idx]) % 256;
    int b = curand(&state[idx]) % 256;

    out_color[idx + 1] = (r << 16) | (g << 8) | b; // Out-of-bounds write
}
