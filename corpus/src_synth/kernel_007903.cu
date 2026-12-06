// task: Compute `half` precision density for particles near a non-rigid boundary
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: input particle positions and densities, size (int)
// bounds: particles is at least size*2 floats, each pair represents (x, y) coordinates followed by density
// launch: gridDim.x * blockDim.x should be >= size / 2

extern "C" __global__ void kernel_entry(float* particles, int size, float boundary_x, float boundary_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * 4 < size * 4) {
        float x1 = particles[idx * 4];
        float y1 = particles[idx * 4 + 1];
        float d1 = particles[idx * 4 + 3];

        float x2 = particles[(idx + 1) * 4];
        float y2 = particles[(idx + 1) * 4 + 1];
        float d2 = particles[(idx + 1) * 4 + 3];

        if (x1 < boundary_x && x2 > boundary_x || x1 > boundary_x && x2 < boundary_x) {
            float t = (boundary_x - x1) / (x2 - x1);
            float y_intersect = y1 + t * (y2 - y1);

            if (fabs(y2 - y1) > 0.001f) {
                float density = d1 + t * (d2 - d1);
                float distance = fabs(y_intersect - boundary_y);
                float pressure = density * distance;
                particles[idx * 4 + 3] = pressure; // WAW race here
            }
        }
    }
}
