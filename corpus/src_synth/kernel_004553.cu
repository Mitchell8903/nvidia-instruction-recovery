// task: Sort `float` array with a custom comparison based on absolute value
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in: input array to sort, n: number of elements
// bounds: n > 0
// launch: grid-stride loop; shared memory not used
extern "C" __global__ void kernel_entry(float* d_in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform a grid-stride sort
    for (int stride = 1; stride < n; stride *= 2) {
        __syncthreads();
        if ((idx % (2 * stride)) == 0 && idx + stride <= n) { // Change to '<=' to make out-of-bounds
            float temp = d_in[idx];
            if (fabsf(temp) > fabsf(d_in[idx + stride])) {
                d_in[idx] = d_in[idx + stride]; // Out-of-bounds write here
                d_in[idx + stride] = temp;
            }
        }
    }
}
