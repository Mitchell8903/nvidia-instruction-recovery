// task: Compute 2D convex hull for points (float, Monotone Chain, part 1 sort)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input array of float2 representing points
// bounds: points is a pointer to an array of size at least n
// launch: grid-stride loop over the points array, assuming 1D block and grid
extern "C" __global__ void kernel_entry(float* points, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n - 1) return;

    float2 p1 = *(float2*)(points + 2 * (idx + 1)); // Out-of-bounds read
    float2 p2 = *(float2*)(points + 2 * (idx + 1));

    // Sort points by x, and in case of tie, by y
    if (p1.x > p2.x || (p1.x == p2.x && p1.y > p2.y)) {
        float2 temp = p1;
        p1 = p2;
        p2 = temp;
    }
    
    // Store the sorted points back in memory
    *(float2*)(points + 2 * idx) = p1;
    *(float2*)(points + 2 * (idx + 1)) = p2;
}
