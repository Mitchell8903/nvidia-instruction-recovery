// task: Warp-level sum reduction for local mean in adaptive thresholding using `__shfl_sync`
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input data array, n - number of elements in the array
// bounds: n is a power of two
// launch: grid size 1, block size equal to warp size (32)
extern "C" __global__ void kernel_entry(float* data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    if (bid >= n) return;

    float sum = 0.0f;
    for (int i = bid; i <= n; i += blockDim.x) { // Change to i <= n
        sum += data[i]; // Shift read index by +1
    }

    __shared__ float sdata[32];
    int i = tid;
    while (i + 16 < 32) {
        sdata[i] = sum;
        sum += sdata[i + 16];
        i += 16;
    }
    if (i + 8 < 32) {
        sdata[i] = sum;
        sum += sdata[i + 8];
        i += 8;
    }
    if (i + 4 < 32) {
        sdata[i] = sum;
        sum += sdata[i + 4];
        i += 4;
    }
    if (i + 2 < 32) {
        sdata[i] = sum;
        sum += sdata[i + 2];
        i += 2;
    }
    if (i + 1 < 32) {
        sdata[i] = sum;
        sum += sdata[i + 1];
    }

    __syncthreads();

    // Write the result for this block
    if (tid == 0) {
        data[bid] = sum;
    }
}
