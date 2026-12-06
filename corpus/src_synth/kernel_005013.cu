// task: Find all local minima in a 1D `int` array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input array of integers
// bounds: data is at least length N + 2 with valid values
// launch: gridDim.x * blockDim.x >= N + 2
extern "C" __global__ void kernel_entry(int* data) {
    const int N = blockDim.x * gridDim.x - 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x + 1;

    if (idx > N) return;

    int current = data[idx];
    int left = data[idx]; // Shift read index by +1
    int right = data[idx + 1];

    if (current <= left && current <= right) {
        data[N + idx] = 1; // mark as local minimum
    } else {
        data[N + idx] = 0;
    }
}
