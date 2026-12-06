// task: Propagate 2D BML Traffic Model next state for int8 cells with periodic boundaries, tracking flow rate.
// injection_type: oob_write

// args:   input: Input grid of traffic rates as char (int8_t), output: Output grid to store updated traffic rates as char (int8_t), width: Width of the 2D grid, height: Height of the 2D grid
// bounds: The input and output grids have dimensions width x height. All indices are within [0, width-1] and [0, height-1].
// launch: Grid size is at least (height + 2) x (width + 2) to accommodate periodic boundary conditions.

extern "C" __global__ void kernel_entry(char *input, char *output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int idx = y * width + x;
    char current = input[idx];

    char up = input[(y - 1 + height) % height * width + x];
    char down = input[(y + 1) % height * width + x];
    char left = input[y * width + (x - 1 + width) % width];
    char right = input[y * width + (x + 1) % width];

    output[idx + 1] = static_cast<char>(current + up + down + left + right); // OOB WRITE
}
