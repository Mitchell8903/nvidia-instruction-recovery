// task: Calculate 2D Wireworld next state for int8 cells with Moore neighborhood and periodic boundaries, counting electron heads.
// injection_type: oob_write

extern "C" __global__ void kernel_entry(char* dev_in, char* dev_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return; // Bounds check

    char current = dev_in[y * width + x];
    char next_state = 0;

    if (current == 1) { // Electron head
        int head_count = 0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dx != 0 || dy != 0) {
                    int nx = (x + dx + width) % width;
                    int ny = (y + dy + height) % height;
                    char neighbor = dev_in[ny * width + nx];
                    if (neighbor == 2) { // Electron tail
                        head_count++;
                    }
                }
            }
        }
        next_state = (head_count == 1 || head_count == 2) ? 3 : 0; // Next state: conductor or dead wire
    } else if (current == 2) { // Electron tail
        next_state = 1; // Next state: electron head
    }

    dev_out[y * width + x + 1] = next_state; // OOB write vulnerability
}
