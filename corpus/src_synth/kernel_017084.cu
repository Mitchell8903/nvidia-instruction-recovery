// task: Determine 2D Wireworld next state, reporting the maximum path length of electrons.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_state: input 2D Wireworld state, out_state: output 2D Wireworld state, gridWidth: width of the grid, gridHeight: height of the grid
// bounds: gridWidth and gridHeight are positive integers
// launch: (gridWidth / blockDim.x) * ((gridHeight + blockDim.y - 1) / blockDim.y)
extern "C" __global__ void kernel_entry(char* in_state, char* out_state, int gridWidth, int gridHeight) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= gridWidth || idy >= gridHeight) {
        return;
    }

    const char state = in_state[idx * gridHeight + idy];
    int pathLength = 0;

    if (state == 1) { // Electron
        int count = 0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                const long long nx = idx + dx;
                const long long ny = idy + dy;
                if (nx >= 0 && nx < gridWidth && ny >= 0 && ny < gridHeight) {
                    if (in_state[nx * gridHeight + ny] == 2) { // Conductor
                        count++;
                    }
                }
            }
        }

        if (count == 1 || count == 2) {
            out_state[idx * gridHeight + idy] = 3; // Next state electron
            pathLength = count;
        } else {
            out_state[idx * gridHeight + idy] = 0; // Dead end or invalid path
        }
    } else if (state == 2) { // Conductor
        out_state[idx * gridHeight + idy] = 2; // Stay conductor
    } else if (state == 3) { // Next state electron
        out_state[idx * gridHeight + idy] = 1; // Electron moves to next state
    }

    __syncthreads();

    if (idx == 0 && idy == 0) {
        int maxPathLength = 0;
        for (long long i = 0; i < gridWidth * gridHeight; ++i) {
            const char s = out_state[i];
            if (s == 3) {
                pathLength = 1;
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        const long long nx = i / gridHeight + dx;
                        const long long ny = i % gridHeight + dy;
                        if (nx >= 0 && nx < gridWidth && ny >= 0 && ny < gridHeight) {
                            if (out_state[nx * gridHeight + ny] == 3) {
                                pathLength++;
                            }
                        }
                    }
                }
                // Injected WAW race
                out_state[i] = pathLength;
            }
        }
    }

    __syncthreads();
}
