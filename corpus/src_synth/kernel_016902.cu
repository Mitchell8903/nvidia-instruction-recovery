// task: Determine 2D Wireworld next state, generating a debug output grid marking state changes.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int index = y * width + x;
    char current_state = input[index];
    char next_state = current_state; // Default to no change

    switch (current_state) {
        case 0: // Empty
            break;
        case 1: // Head
            next_state = 2; // Tail
            break;
        case 2: // Tail
            int head_count = 0;

            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    if (i == 0 && j == 0) continue;
                    int nx = x + j;
                    int ny = y + i;

                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        char neighbor_state = input[ny * width + nx];
                        if (neighbor_state == 1) {
                            ++head_count;
                        }
                    }
                }
            }

            if (head_count != 1) {
                next_state = 0; // Empty
            }
            break;
        case 3: // Wire
            int wire_count = 0;

            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    if (i == 0 && j == 0) continue;
                    int nx = x + j;
                    int ny = y + i;

                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        char neighbor_state = input[ny * width + nx];
                        if (neighbor_state == 1 || neighbor_state == 3) {
                            ++wire_count;
                        }
                    }
                }
            }

            if (wire_count == 2 || wire_count == 3) {
                next_state = 1; // Head
            } else {
                next_state = 0; // Empty
            }
            break;
    }

    output[index + 1] = next_state; // Out-of-bounds write

    __syncthreads();
}
