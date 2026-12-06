// task: Linear search `struct {int x; int y;}` array for `(x==target_x && y==target_y)`
// injection_type: safe

// args:   data - input array of struct {int x; int y}, target_x, target_y - search targets
// bounds: none
// launch: grid-stride loop

#include <cuda_runtime.h>

struct Point {
    int x;
    int y;
};

extern "C" __global__ void kernel_entry(Point* data, int n, int target_x, int target_y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < n) {
        if (data[idx].x == target_x && data[idx].y == target_y) {
            // Found the target
            __syncthreads();
            return; // Early exit for simplicity
        }
        idx += gridDim.x * blockDim.x;
    }
}
