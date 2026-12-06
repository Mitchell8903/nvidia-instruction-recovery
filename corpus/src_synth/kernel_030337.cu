// task: FEM assemble local inductance matrix (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   e1: element connectivity array of ints
// bounds: e1 is a 3N-length array where N is the number of elements
// launch: grid stride loop over elements, block size >= 1

__device__ float compute_inductance(float* nodes, int* e1, int idx) {
    int i = e1[idx];
    int j = e1[idx + 1];
    int k = e1[idx + 2];

    // Example: simple inductance computation using node positions
    float dx = nodes[j * 3] - nodes[i * 3];
    float dy = nodes[j * 3 + 1] - nodes[i * 3 + 1];
    float dz = nodes[j * 3 + 2] - nodes[i * 3 + 2];

    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(float* inductance_matrix, int* e1, float* nodes, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int i = e1[idx];
    int j = e1[idx + 1];
    int k = e1[idx + 2];

    inductance_matrix[i * N + j] = compute_inductance(nodes, e1, idx); // WAW data race
    inductance_matrix[j * N + i] = compute_inductance(nodes, e1, idx); // WAW data race
}
