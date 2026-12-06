// task: CC label propagation with concurrent queue updates (int labels)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input data array, labels: input labels array, output_labels: output labels array
// bounds: data and labels have the same size, size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x equals size

extern "C" __global__ void kernel_entry(int* data, int* labels, int* output_labels, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    int label = labels[tid];
    int max_label = label; // Removed atomicCAS and replaced with a plain write

    for (int i = 1; i < size; ++i) {
        if (data[tid] == data[(tid + i) % size]) {
            int other_label = labels[(tid + i) % size];
            if (other_label > max_label) {
                max_label = other_label;
            }
        }
    }

    output_labels[tid] = max_label; // Removed if (threadIdx.x == 0)
}
