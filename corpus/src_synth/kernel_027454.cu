// task: Perform DPCM encoding on a 1D scan line of pixels (int, global memory)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* in, int* out, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (x >= width) {
        return;
    }
    
    if (x == 0) {
        out[x] = in[x];
    } else {
        out[x] = in[x] - in[x - 1];
    }
}
