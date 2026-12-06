// task: Compute connected components in a 3D binary volume (labeling, int).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   volume: input 3D binary volume, label: output labels, width: grid width, height: grid height, depth: grid depth
// bounds: width > 0, height > 0, depth > 0
// launch: (gridDim.x, blockDim.x) = ((width + 15) / 16, (height + 15) / 16), (blockDim.y, blockDim.y) = ((depth + 7) / 8)
extern "C" __global__ void kernel_entry(char* volume, int* label, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    int idx = z * width * height + y * width + x;
    if (volume[idx] == 0) {
        label[idx] = -1; // Background
        return;
    }

    __shared__ char shared_volume[16][17]; // Adjust for boundary conditions
    __syncthreads();

    int label_val = idx;
    int prev_label;

    do {
        prev_label = label[label_val];
        if (prev_label == -1) break; // Background

        int sx, sy, sz;
        sx = sy = sz = 0;
        if (x > 0) {
            sx = label[label_val - 1] != -1 ? label[label_val - 1] : prev_label;
        }
        if (y > 0) {
            sy = label[label_val - width] != -1 ? label[label_val - width] : prev_label;
        }
        if (z > 0) {
            sz = label[label_val - width * height] != -1 ? label[label_val - width * height] : prev_label;
        }

        int min_label = sx;
        if (sy < min_label) min_label = sy;
        if (sz < min_label) min_label = sz;

        if (min_label == prev_label) break; // Already connected

        __syncthreads();

        // WAW data race injection: remove the conditional check
        label_val = min_label;
    } while (prev_label != label[label_val]);

    // WAW data race injection: replace atomic with non-atomic write
    label[idx] = label_val; // Race condition here
}
