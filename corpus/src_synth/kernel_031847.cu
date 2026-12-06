// task: Update cell states for a 2D CA model using shared memory (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input 2D grid, out: output 2D grid, sizeX: grid width, sizeY: grid height
// bounds: in and out must be at least (sizeX + 2) x (sizeY + 2) to account for boundary cells
// launch: grids of size ((sizeX + blockDim.x - 1) / blockDim.x + 1) x ((sizeY + blockDim.y - 1) / blockDim.y + 1)

extern "C" __global__ void kernel_entry(int* in, int* out, int sizeX, int sizeY) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    // Compute global indices with boundary padding
    const int gxi = bx * blockDim.x + tx - 1;
    const int gyi = by * blockDim.y + ty - 1;

    // Bounds check to avoid out-of-bounds accesses
    if (gxi >= 0 && gxi < sizeX && gyi >= 0 && gyi < sizeY) {
        int sum = 0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                // Bounds check within the neighborhood
                if (gxi + i >= 0 && gxi + i < sizeX && gyi + j >= 0 && gyi + j < sizeY) {
                    sum += in[(gyi + j) * (sizeX + 2) + (gxi + i)];
                }
            }
        }

        // Apply a simple rule: live cells with 3 neighbors survive, dead cells with 3 neighbors become alive
        if ((in[gyi * (sizeX + 2) + gxi] == 1 && sum == 4) || (in[gyi * (sizeX + 2) + gxi] == 0 && sum == 3)) {
            out[gyi * (sizeX + 2) + gxi] = 1;
        } else {
            out[gyi * (sizeX + 2) + gxi] = 0;
        }
    }

    // Barrier to ensure all threads have written before reading
    __syncthreads();

    // Introduce out-of-bounds write by shifting the index by +1
    if (gxi >= 0 && gxi < sizeX && gyi >= 0 && gyi < sizeY) {
        out[gyi * (sizeX + 2) + gxi + 1] = out[gyi * (sizeX + 2) + gxi];
    }
}
