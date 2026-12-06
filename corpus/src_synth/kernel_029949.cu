// task: Perform 2D orientation test for integer coordinates with high precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a (int): x coordinate of first point
// bounds: none
// launch: grid-stride loop over all pairs of points, block size >= 1
extern "C" __global__ void kernel_entry(int *a) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 2) return; // Only compare second point onwards

    const int a_x = a[0];
    const int a_y = a[1];
    const int b_x = a[idx * 2];
    const int b_y = a[idx * 2 + 1];

    __shared__ int s_a_x, s_a_y, s_b_x, s_b_y;
    if (threadIdx.x == 0) {
        s_a_x = a_x; s_a_y = a_y;
        s_b_x = b_x; s_b_y = b_y;
    }
    __syncthreads();

    const int dx = s_b_x - s_a_x;
    const int dy = s_b_y - s_a_y;

    int result = 0;
    if (threadIdx.x % 2 == 0) { // Divergent branch
        if (dx * dy > 0) {
            result = 1; // Clockwise
        } else if (dx * dy < 0) {
            result = -1; // Counterclockwise
        }
    }

    a[idx * 2 + 2] = result;
}
