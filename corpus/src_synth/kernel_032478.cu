// task: Neighbor list generation (float, cell list, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input float array of size N
// bounds: 0 <= i < N
// launch: grid-stride loop, 1D block with blockDim.x threads

__device__ void add_to_list(float* list, int* indices, int& count, float value, int index) {
    if (count >= 50) return; // limit list size to avoid overflow
    if (list[count] != -1.0f) return; // list already full
    list[count] = value;
    indices[count] = index;
    ++count;
}

extern "C" __global__ void kernel_entry(float* data, float* output_list, int* output_indices, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float val = data[idx];
    int count = 0;
    for (long long i = 0; i < N; ++i) {
        if (i == idx) continue;
        const float diff = val - data[i];
        if (diff * diff <= 1.0f) { // simple distance check
            add_to_list(output_list, output_indices, count, data[i], i);
        }
    }

    __syncthreads(); // divergent_thread: move this barrier inside the loop
}
