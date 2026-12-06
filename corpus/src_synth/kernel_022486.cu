// task: Parallel 3-opt swaps for a batch of ant paths (int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   paths - [in/out] batch of paths, each represented as an array of ints
// bounds: paths is a 2D array with dimensions [batch_size][path_length], where path_length > 3
// launch: grid size = (batch_size,), block size = (1,)
extern "C" __global__ void kernel_entry(int* paths, int batch_size, int path_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    for (int i = 0; i < path_length - 2; ++i) {
        for (int j = i + 1; j < path_length - 1; ++j) {
            for (int k = j + 1; k <= path_length; ++k) { // Injected change: change "<" to "<="
                int a = paths[idx * path_length + i];
                int b = paths[idx * path_length + j];
                int c = paths[idx * path_length + k]; // Out-of-bounds read here if k == path_length

                // Perform the 3-opt swap
                if ((i == 0 || (i > 0 && paths[idx * path_length + i - 1] != c)) &&
                    (k == path_length - 1 || (k < path_length - 1 && paths[idx * path_length + k + 1] != a))) {
                    paths[idx * path_length + i] = c;
                    paths[idx * path_length + j] = a;
                    paths[idx * path_length + k] = b;
                }
            }
        }
    }
}
