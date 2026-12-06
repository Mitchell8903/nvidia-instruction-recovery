// task: Calculate perimeter of a binary mask using 4-connectivity `int` output
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   mask (input int*), width (int), height (int)
// bounds: mask is width * height elements, width and height are positive
// launch: grid-stride loop over pixels

__device__ __forceinline__ bool is_valid(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

extern "C" __global__ void kernel_entry(const int* mask, int width, int height, int* perimeter) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (!is_valid(x, y, width, height)) return;

    __shared__ bool shared_mask[16][16];
    shared_mask[threadIdx.y][threadIdx.x] = mask[y * width + x] != 0;
    __syncthreads();

    int px = 0;
    if (is_valid(x - 1, y, width, height) && !shared_mask[threadIdx.y][threadIdx.x - 1]) px++;
    if (is_valid(x + 1, y, width, height) && !shared_mask[threadIdx.y][threadIdx.x + 1]) px++;
    if (is_valid(x, y - 1, width, height) && !shared_mask[threadIdx.y - 1][threadIdx.x]) px++;
    if (is_valid(x, y + 1, width, height) && !shared_mask[threadIdx.y + 1][threadIdx.x]) px++;

    __syncthreads();
    // Injected WAW data race: remove atomicAdd and replace with a plain non-atomic write
    perimeter[0] += px;  // This causes a write-after-write conflict
}
