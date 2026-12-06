// task: 2D lifting scheme IDWT for integer data (Haar, int32, column-wise)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int32_t haar_lift(int32_t a, int32_t b) {
    return a + (b >> 1);
}

__device__ int32_t haar_unlift(int32_t a, int32_t b) {
    return (a - b + 1) >> 1;
}

extern "C" __global__ void kernel_entry(const int32_t* idata, int32_t* odata, int H, int W) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * W) return;

    int32_t x = idx % W;
    int32_t y = idx / W;

    int32_t a = idata[idx];
    int32_t b = idata[(y + 1) * W + x];

    odata[idx] = b; // Injected write-after-write race
}
