// task: WTA disparity selection with uniqueness check (float costs to int16 disparity)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* costs - input cost matrix, short* disparities - output disparity map, int rows - number of rows, int cols - number of columns
// bounds: rows > 0, cols > 0
// launch: grid stride loop over rows

extern "C" __global__ void kernel_entry(float* costs, short* disparities, int rows, int cols) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    float min_cost = __FLT_MAX__;
    short min_disp = 0;

    for (int d = 0; d < cols; ++d) {
        const int idx = row * cols + col;
        const float cost = costs[idx];

        if (cost < min_cost || (cost == min_cost && d < min_disp)) {
            min_disp = static_cast<short>(d); // Move write before read
            min_cost = cost; // Correct order of operations
        }
    }

    disparities[row * cols + col] = min_disp;
}
