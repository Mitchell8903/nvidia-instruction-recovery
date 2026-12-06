// task: DBSCAN: Extract unique cluster IDs from the final label array
// injection_type: safe

#include <cuda_runtime.h>

// args:   labels: input label array of size N, points: number of points
// bounds: N > 0, points > 0
// launch: grid-stride loop required
extern "C" __global__ void kernel_entry(char* labels, int points) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= points) return;

    char label = labels[index];
    if (label == -1) return; // Skip noise points

    for (int i = 0; i < points; ++i) {
        if (labels[i] == label && i != index) {
            labels[i] = -2; // Mark as visited
        }
    }
}
