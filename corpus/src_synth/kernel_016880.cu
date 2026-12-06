// task: Calculate 2D Margolus CA next state for `bool` states using 2x2 block rules and fixed boundaries.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ bool rule_2x2(bool a, bool b, bool c, bool d) {
    return (a && !b && !c && !d);
}

extern "C" __global__ void kernel_entry(bool* in, bool* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * static_cast<long long>(width) + x;
        bool a = in[idx - static_cast<long long>(width) - 1];
        bool b = in[idx - static_cast<long long>(width)];
        bool c = in[idx - 1];
        bool d = in[idx];

        out[idx] = rule_2x2(b, a, c, d); // Swap read and write order
    }
}
