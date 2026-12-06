// task: Perform elitist replacement by copying N best float individuals to next generation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr (input array of floats), N (number of best elements to copy), out (output array)
// bounds: arr has at least N elements, out has space for N elements
// launch: grid size = (N + 255) / 256, block size = 256

extern "C" __global__ void kernel_entry(float* arr, int N, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = arr[idx]; // Remove atomic guard
    }
}
