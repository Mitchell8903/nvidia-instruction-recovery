// task: Trilinear 3D interpolation with cooperative groups for 2x2x2 block processing
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    int depth,
    float x,
    float y,
    float z
) {
    long long linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (linearIndex >= width * height * depth) return;

    int xIdx = linearIndex % width;
    int yIdx = (linearIndex / width) % height;
    int zIdx = linearIndex / (width * height);

    float xFrac = x - floorf(x);
    float yFrac = y - floorf(y);
    float zFrac = z - floorf(z);

    int x0 = floorf(x);
    int y0 = floorf(y);
    int z0 = floorf(z);

    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);
    int z1 = min(z0 + 1, depth - 1);

    float q000 = input[z0 * width * height + y0 * width + x0];
    float q001 = input[z0 * width * height + y0 * width + x1];
    float q010 = input[z0 * width * height + y1 * width + x0];
    float q011 = input[z0 * width * height + y1 * width + x1];

    float q100 = input[z1 * width * height + y0 * width + x0];
    float q101 = input[z1 * width * height + y0 * width + x1];
    float q110 = input[z1 * width * height + y1 * width + x0];
    float q111 = input[z1 * width * height + y1 * width + x1];

    float a00 = q000 + (q001 - q000) * xFrac;
    float a01 = q010 + (q011 - q010) * xFrac;
    float a10 = q100 + (q101 - q100) * xFrac;
    float a11 = q110 + (q111 - q110) * xFrac;

    float b0 = a00 + (a01 - a00) * yFrac;
    float b1 = a10 + (a11 - a10) * yFrac;

    // Introduce WAW data race by removing the atomicWrite guard
    output[linearIndex] = b0 + (b1 - b0) * zFrac;  // This line was originally atomicAdd(output[linearIndex], b0 + (b1 - b0) * zFrac);
}
