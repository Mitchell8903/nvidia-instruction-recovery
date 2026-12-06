// task: Cost volume construction (per-pixel correlation, half, limited search range)
// injection_type: safe

#include <cuda_runtime.h>

// args:   img1: input image 1 (char*), img2: input image 2 (char*), cost_volume: output cost volume (unsigned short*), width: image width (int), height: image height (int), search_range: half-search range (int)
// bounds: width > 0, height > 0, search_range >= 0
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = height, blockDim.x = block width for parallel pixels

__device__ unsigned short calc_cost(char pixel1, char pixel2) {
    int diff = static_cast<int>(pixel1) - static_cast<int>(pixel2);
    return static_cast<unsigned short>(diff * diff);
}

extern "C" __global__ void kernel_entry(const char* img1, const char* img2, unsigned short* cost_volume, int width, int height, int search_range) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int row = idx / width;
    int col = idx % width;

    for (int offset = -search_range; offset <= search_range; ++offset) {
        int col_search = col + offset;
        if (col_search < 0 || col_search >= width) continue;

        cost_volume[row * width + col] += calc_cost(img1[idx], img2[row * width + col_search]);
    }
}
