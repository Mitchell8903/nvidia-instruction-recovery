// task: Calculate streamline travel times (float, numerical integration along streamlines)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   field_data: pointer to the 3D grid data
//         field_size: array of size 3 containing the dimensions of the grid
//         start_points: pointer to the start points of the streamlines
//         num_start_points: number of streamline start points
//         travel_times: output array for storing the travel times
// bounds: field_data is a float 3D array with dimensions [field_size[0]][field_size[1]][field_size[2]]
// launch: gridDim.x * blockDim.x should be at least num_start_points
extern "C" __global__ void kernel_entry(float* field_data, int* field_size, float* start_points, int num_start_points, float* travel_times) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_start_points) return;

    float x0 = start_points[idx * 3];
    float y0 = start_points[idx * 3 + 1];
    float z0 = start_points[idx * 3 + 2];

    int ix = static_cast<int>(x0);
    int iy = static_cast<int>(y0);
    int iz = static_cast<int>(z0);

    if (ix < 0 || ix >= field_size[0] || iy < 0 || iy >= field_size[1] || iz < 0 || iz >= field_size[2]) return;

    float dx = x0 - ix;
    float dy = y0 - iy;
    float dz = z0 - iz;

    float travel_time = 0.0f;
    int steps = 0;

    while (ix >= 0 && ix < field_size[0] && iy >= 0 && iy < field_size[1] && iz >= 0 && iz < field_size[2]) {
        travel_time += field_data[iz * field_size[1] * field_size[0] + iy * field_size[0] + ix];
        steps++;

        float val = field_data[iz * field_size[1] * field_size[0] + iy * field_size[0] + ix];

        if (val == 0.0f) break;

        float nx = dx / val;
        float ny = dy / val;
        float nz = dz / val;

        ix += static_cast<int>(nx);
        iy += static_cast<int>(ny);
        iz += static_cast<int>(nz);

        dx -= nx * val;
        dy -= ny * val;
        dz -= nz * val;
    }

    travel_times[idx] = travel_time / steps; // Removed __syncthreads() to introduce WAR race
}
