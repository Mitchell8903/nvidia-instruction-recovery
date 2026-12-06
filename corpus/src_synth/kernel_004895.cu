// task: Ternary search `float` array for minimum of a unimodal function
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input array of floats, n - size of the array
// bounds: n > 0
// launch: grid-stride loop with block size 1, multiple grids as needed

extern "C" __global__ void kernel_entry(float* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 2) {
        float x0 = data[idx];
        float x1 = data[idx + 1];
        float x2 = data[idx + 2];

        if (x0 > x1 && x1 < x2) {
            *data = idx + 1; // Found minimum at x1
        }
    }
}
