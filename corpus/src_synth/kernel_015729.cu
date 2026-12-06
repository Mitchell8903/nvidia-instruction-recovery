// task: Compute `int` mask for identifying regions of active glacier melt.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input array containing elevation and temperature values
// bounds: data is a 2D array with dimensions width x height
// launch: one block per row, full threadblock per block
extern "C" __global__ void kernel_entry(int* data, int width, int height) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (bid >= height) return;

    __shared__ int shared_data[256];
    shared_data[tid] = data[bid * width + tid];
    __syncthreads();

    const int x = tid;
    const int y = bid;

    if (x < width - 1 && y < height - 1) {
        int current_elevation = shared_data[x];
        int next_elevation = shared_data[x + 1]; // Remove bounds check
        float temperature = static_cast<float>(data[y * width + x + width]);

        if (temperature > 0.0f && current_elevation > next_elevation) {
            data[y * width + x] |= 0x8000;
        }
    }
}
