// task: 2D lifting scheme DWT for integer data (Haar, int32, row-wise)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in[]: input array, out[]: output array, width: number of columns, height: number of rows
// bounds: 0 <= x < width, 0 <= y < height, width and height must be powers of two
// launch: grid stride loop with (width / blockDim.x) threads per block along x, (height / blockDim.y) blocks along y
extern "C" __global__ void kernel_entry(int32_t* in, int32_t* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;

    if (x % 2 == 0) {
        out[idx] = in[idx] + in[idx + 1]; // OOB read here
    } else {
        out[idx] = in[idx] - in[idx - 1];
    }
}
