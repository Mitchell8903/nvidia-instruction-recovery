// task: Perform 2D edge flip using `int` coordinates and `int` indices
// injection_type: safe

#include <cuda_runtime.h>

// args:   coords - 2D array of int coordinates, size - number of points
// bounds: coords is a valid pointer, size > 0
// launch: grid and block sizes must be such that all points are processed
extern "C" __global__ void kernel_entry(int* coords, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Read coordinates
    int x = coords[2 * idx];
    int y = coords[2 * idx + 1];

    // Perform edge flip (example: reflect across y-axis)
    coords[2 * idx] = -x;

    // Ensure bounds are not violated
    if (coords[2 * idx] < 0) {
        coords[2 * idx] = 0;
    }
}
