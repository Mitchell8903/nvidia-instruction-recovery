// task: Update tracer concentrations using Streamline simulation (float, advection along streamlines)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   tracer_data: float* - input/output array of tracer concentrations
// bounds: tracer_data has dimensions [nx, ny]
// launch: threads/block = 16x16, blocks/grid = (ceil(nx/256), ceil(ny/256))
extern "C" __global__ void kernel_entry(float* tracer_data, float* streamline_data, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    const int idx = y * nx + x;
    float dx = streamline_data[idx * 2];
    float dy = streamline_data[idx * 2 + 1];

    // Perform advection along the streamline
    float new_x = x + dx;
    float new_y = y + dy;

    // Wrap around boundaries
    if (new_x < 0) new_x += nx;
    else if (new_x >= nx) new_x -= nx;
    if (new_y < 0) new_y += ny;
    else if (new_y >= ny) new_y -= ny;

    const int new_idx = static_cast<int>(new_y * nx + new_x);
    tracer_data[idx] = tracer_data[new_idx]; // OOB read here
}
