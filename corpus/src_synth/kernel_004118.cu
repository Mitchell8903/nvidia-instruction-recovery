// task: CC boundary node detection (bool is_boundary)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* input,
    bool* output,
    int width,
    int height,
    int depth)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height * depth)) {
        return;
    }

    const int x = static_cast<int>(idx % width);
    const int y = static_cast<int>((idx / width) % height);
    const int z = idx / (width * height);

    if (
        (x == 0 || input[(z * height + y) * width + x - 1] != input[idx]) ||
        (x == width - 1 || input[(z * height + y) * width + x + 2] != input[idx]) || // Out-of-bounds read
        (y == 0 || input[(z * height + y - 1) * width + x] != input[idx]) ||
        (y == height - 1 || input[(z * height + y + 1) * width + x] != input[idx]) ||
        (z == 0 || input[((z - 1) * height + y) * width + x] != input[idx]) ||
        (z == depth - 1 || input[((z + 1) * height + y) * width + x] != input[idx])
    ) {
        output[idx] = true;
    } else {
        output[idx] = false;
    }
}
